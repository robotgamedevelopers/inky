"""Exercise compatible feature pairs in a local Metal server and save actual dispatch counters."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
import json
import os
from pathlib import Path
import re
import secrets
import subprocess
import time
import urllib.request


def flags(drafter):
    return {
        'logits': ['--loopcd', '0.5'],
        'top2': ['--loopcd-raw-top2'],
        'hidden': ['--loopcd-hidden', '0.3'],
        'q8': ['--q8-four-outputs'],
        'lookup': ['--prompt-lookup', '--lookup-min3'],
        'packed': ['--prompt-lookup', '--packed-verify-head'],
        'neural': ['--dspark', str(drafter), '--dspark-markov-shortlist', '32'],
        'short': ['--mixed-short-prefill-first'],
        'mixed': ['--mixed-loopcd-prefill'],
    }


def fetch(url, body=None, key=None):
    headers = {'Content-Type': 'application/json'}
    if key:
        headers['Authorization'] = 'Bearer ' + key
    data = json.dumps(body).encode() if body is not None else None
    with urllib.request.urlopen(urllib.request.Request(url, data=data, headers=headers), timeout=90) as response:
        return json.load(response)


def run(args, group, folder):
    features = flags(args.drafter)
    opts = [word for name in group for word in features[name]]
    key = secrets.token_urlsafe(32)
    env = dict(os.environ, INK_OPERATOR_KEY_ENV='INK_MATRIX_OPERATOR', INK_MATRIX_OPERATOR=key)
    # Small live workload; rate comparisons use the pinned card benchmark and preset width.
    cmd = [str(args.binary), 'serve', '--no-preset', '--kv8', '--kv-stitch', '--effort', 'low',
           '--queue', '128', '--response-timeout', '600', '-m', str(args.model), '--bind', '127.0.0.1:0',
           '-c', '4096', '-n', '48', '--lanes', '6', '--spill-dir', str(folder/'spill'), *opts]
    logfile = folder/'server.log'
    with logfile.open('wb') as log:
        proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 120
            while time.monotonic() < deadline:
                match = re.search(r'http://127\.0\.0\.1:(\d+)/v1', logfile.read_text(errors='replace'))
                if match:
                    break
                if proc.poll() is not None:
                    raise RuntimeError('server startup failed, see ' + str(logfile))
                time.sleep(0.15)
            else:
                raise TimeoutError(str(logfile))
            addr = 'http://127.0.0.1:' + match[1]
            def snapshot():
                return {'health': fetch(addr+'/health'), 'metrics': fetch(addr+'/metrics', key=key)}
            before = snapshot()
            def complete(prompt, guided, limit):
                body = {'model':'inkling-2-mini', 'messages':[{'role':'user','content':prompt}],
                        'temperature':0, 'max_tokens':limit, 'reasoning_effort':0,
                        'loopcd_omega':0.5 if guided else 0}
                result=fetch(addr+'/v1/chat/completions', body)
                count=result['usage']['completion_tokens']
                if count<=0:
                    raise ValueError('empty completion')
                return count
            # Stagger guided prefill after plain decoders. Repetitive and freeform lanes exercise
            # lookup hits and neural fallback. API omega enables raw-top2 without changing the default.
            guided = bool({'logits','top2','mixed'} & set(group))
            prefix = 'int main(void) { return 0; }\n'
            with ThreadPoolExecutor(max_workers=6) as pool:
                jobs = [pool.submit(complete, prefix*8+'Continue the preceding program repeatedly.', False, 48),
                        pool.submit(complete, 'List five simple integer algorithms.', False, 48)]
                deadline = time.monotonic()+5
                while time.monotonic()<deadline and fetch(addr+'/health')['active_lanes']==0:
                    time.sleep(.05)
                for n in (80,10,48,25):
                    jobs.append(pool.submit(complete,prefix*n+'Copy the code above.',guided and n in (80,48),24))
                tokens=[future.result() for future in jobs]
            return dict(features=group, argv=cmd, generated_tokens=tokens, before=before, after=snapshot())
        finally:
            proc.terminate()
            try:
                proc.wait(15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for opt in ['binary','model','drafter','output']:
        p.add_argument('--'+opt,type=Path,required=True)
    p.add_argument('--groups', nargs='+', help='comma-separated names per run; defaults to all applicable pairs and controls')
    args=p.parse_args()
    names=list(flags(args.drafter))
    groups=[[]]+[[n] for n in names]+[list(pair) for pair in combinations(names,2)]+[names]
    if args.groups:
        groups=[[] if g=='baseline' else g.split(',') for g in args.groups]
    args.output.mkdir(parents=True,exist_ok=True)
    for group in groups:
        folder=args.output/('-'.join(group) or 'baseline')
        folder.mkdir(exist_ok=True)
        if (folder/'result.json').exists():
            continue
        result=run(args,group,folder)
        temp=folder/'result.tmp'
        temp.write_text(json.dumps(result,sort_keys=True)+'\n')
        temp.replace(folder/'result.json')
        print('finished',folder.name,flush=True)
if __name__=='__main__':
    main()
