package main

// A small reader for the block-style YAML subset GitHub workflow files use. It fails closed: anchors, aliases, tags,
// merge keys, complex keys, directives, multi-line flow collections, multi-line quoted scalars, plain scalars that
// continue on the next line, duplicate keys and tab indentation are errors, so a construct this reader might read
// differently from GitHub's parser is rejected instead of being checked wrongly.

import (
	"fmt"
	"strings"
	"unicode/utf8"
)

type kind int

const (
	nullNode kind = iota
	scalarNode
	seqNode
	mapNode
)

type node struct {
	kind  kind
	value string
	items []*node
	keys  []string
	vals  map[string]*node
	line  int
}

// hasKeyFold reports whether the mapping has key in any letter case.
func (n *node) hasKeyFold(key string) bool {
	for _, k := range n.keys {
		if strings.EqualFold(k, key) {
			return true
		}
	}
	return false
}

func (n *node) get(key string) *node {
	if n == nil || n.kind != mapNode {
		return nil
	}
	return n.vals[key]
}

type parser struct {
	file  string
	lines []string
	i     int
}

type parseError struct{ msg string }

func (e *parseError) Error() string { return e.msg }

func (p *parser) fail(line int, format string, a ...any) {
	panic(&parseError{fmt.Sprintf("%s:%d: %s", p.file, line+1, fmt.Sprintf(format, a...))})
}

// parseYAML reads one YAML document whose root is a mapping.
func parseYAML(file string, data []byte) (root *node, err error) {
	text := strings.ReplaceAll(string(data), "\r\n", "\n")
	if err := checkCharacters(file, text); err != nil {
		return nil, err
	}
	p := &parser{file: file, lines: strings.Split(text, "\n")}
	defer func() {
		if r := recover(); r != nil {
			pe, ok := r.(*parseError)
			if !ok {
				panic(r)
			}
			root, err = nil, pe
		}
	}()
	if idx, ind, ok := p.peek(); ok && ind == 0 {
		switch t := strings.TrimRight(p.lines[idx], " "); {
		case strings.HasPrefix(t, "%"):
			p.fail(idx, "YAML directives are not supported")
		case t == "---":
			p.i = idx + 1
		}
	}
	idx, ind, ok := p.peek()
	if !ok {
		p.fail(len(p.lines)-1, "empty document")
	}
	if ind != 0 {
		p.fail(idx, "the document root must start in column 1")
	}
	root = p.parseMap(0)
	if idx, _, ok := p.peek(); ok {
		p.fail(idx, "unexpected content after the document root (a second document or a mis-indented line)")
	}
	return root, nil
}

// checkCharacters refuses every character that some YAML parser reads as a line break, or that YAML does not allow
// in a stream, once CRLF has been folded to LF: a bare CR, NEL, LS and PS (line breaks in YAML 1.1, which GitHub's
// parser may follow), NUL and the other C0 and C1 controls except tab and LF, DEL, a byte order mark, and invalid
// UTF-8. A line break this reader missed could hide a trigger inside what it reads as a comment.
func checkCharacters(file, text string) error {
	line := 1
	for i, r := range text {
		bad := ""
		switch {
		case r == '\n':
			line++
		case r == '\t':
		case r == utf8.RuneError && !strings.HasPrefix(text[i:], "\uFFFD"):
			bad = "invalid UTF-8"
		case r == '\r':
			bad = "a carriage return that is not part of CRLF"
		case r == '\u0085', r == '\u2028', r == '\u2029':
			bad = fmt.Sprintf("the line break U+%04X", r)
		case r == '\uFEFF':
			bad = "a byte order mark"
		case r < 0x20, r >= 0x7F && r <= 0x9F:
			bad = fmt.Sprintf("the control character U+%04X", r)
		}
		if bad != "" {
			return &parseError{fmt.Sprintf("%s:%d: %s is not allowed in a workflow", file, line, bad)}
		}
	}
	return nil
}

func isBlank(s string) bool { return strings.TrimLeft(s, " \t") == "" }

// peek returns the next line that is neither blank nor a comment, without consuming it.
func (p *parser) peek() (idx, indent int, ok bool) {
	for j := p.i; j < len(p.lines); j++ {
		l := p.lines[j]
		if isBlank(l) {
			continue
		}
		n := 0
		for n < len(l) && l[n] == ' ' {
			n++
		}
		if l[n] == '\t' {
			p.fail(j, "tab in indentation")
		}
		if l[n] == '#' {
			continue
		}
		return j, n, true
	}
	return 0, 0, false
}

func isSeqEntry(text string) bool { return text == "-" || strings.HasPrefix(text, "- ") }

func (p *parser) parseBlock(col int) *node {
	idx, ind, ok := p.peek()
	if !ok || ind < col {
		return &node{kind: nullNode}
	}
	if isSeqEntry(strings.TrimRight(p.lines[idx][ind:], " ")) {
		return p.parseSeq(ind)
	}
	return p.parseMap(ind)
}

func (p *parser) parseMap(col int) *node {
	m := &node{kind: mapNode, vals: map[string]*node{}}
	for {
		idx, ind, ok := p.peek()
		if !ok || ind < col {
			break
		}
		if m.line == 0 && len(m.keys) == 0 {
			m.line = idx + 1
		}
		if ind > col {
			p.fail(idx, "unexpected indentation (a plain scalar continued on the next line is not supported)")
		}
		text := strings.TrimRight(p.lines[idx][col:], " ")
		if isSeqEntry(text) {
			p.fail(idx, "a sequence entry where a mapping key was expected")
		}
		key, rest, isKey := p.splitKey(idx, text)
		if !isKey {
			p.fail(idx, "expected a mapping key")
		}
		if key == "<<" {
			p.fail(idx, "merge keys are not supported")
		}
		if m.hasKeyFold(key) {
			p.fail(idx, "duplicate key %q (keys are compared ignoring case)", key)
		}
		p.i = idx + 1
		m.keys = append(m.keys, key)
		m.vals[key] = p.parseValue(idx, col, rest)
	}
	return m
}

// parseValue reads what follows "key:" (or "- ") on line idx, whose parent starts in column col.
func (p *parser) parseValue(idx, col int, rest string) *node {
	r := strings.TrimLeft(rest, " ")
	if r == "" || strings.HasPrefix(r, "#") {
		nidx, nind, ok := p.peek()
		switch {
		case ok && nind > col:
			return p.parseBlock(nind)
		case ok && nind == col && isSeqEntry(strings.TrimRight(p.lines[nidx][col:], " ")):
			return p.parseSeq(col)
		}
		return &node{kind: nullNode, line: idx + 1}
	}
	if r[0] == '|' || r[0] == '>' {
		return p.blockScalar(idx, col, r)
	}
	return p.inline(idx, r)
}

func (p *parser) parseSeq(col int) *node {
	s := &node{kind: seqNode}
	for {
		idx, ind, ok := p.peek()
		if !ok || ind < col {
			break
		}
		if s.line == 0 {
			s.line = idx + 1
		}
		if ind > col {
			p.fail(idx, "unexpected indentation inside a sequence")
		}
		text := strings.TrimRight(p.lines[idx][col:], " ")
		if !isSeqEntry(text) {
			break
		}
		after := text[1:]
		content := strings.TrimLeft(after, " ")
		newcol := col + 1 + len(after) - len(content)
		p.i = idx + 1
		if _, _, isKey := p.splitKey(idx, content); content != "" && (isSeqEntry(content) || isKey) {
			// The entry is a nested mapping or sequence that starts on the dash's line: re-read that line with
			// the dash blanked out, so the nested block starts at the content's column.
			p.lines[idx] = strings.Repeat(" ", newcol) + content
			p.i = idx
			s.items = append(s.items, p.parseBlock(newcol))
			continue
		}
		s.items = append(s.items, p.parseValue(idx, col, content))
	}
	return s
}

func (p *parser) blockScalar(idx, col int, header string) *node {
	h := header
	if i := strings.Index(h, " #"); i >= 0 {
		h = h[:i]
	}
	h = strings.TrimRight(h, " ")
	if strings.TrimLeft(h[1:], "+-0123456789") != "" {
		p.fail(idx, "unsupported block scalar header %q", header)
	}
	var body []string
	indent := -1
	j := idx + 1
	for ; j < len(p.lines); j++ {
		l := p.lines[j]
		if isBlank(l) {
			body = append(body, "")
			continue
		}
		n := len(l) - len(strings.TrimLeft(l, " "))
		if n <= col {
			break
		}
		if indent < 0 {
			indent = n
		}
		if n < indent {
			p.fail(j, "block scalar line indented less than its first line")
		}
		body = append(body, l[indent:])
	}
	p.i = j
	return &node{kind: scalarNode, value: strings.TrimRight(strings.Join(body, "\n"), "\n"), line: idx + 1}
}

// splitKey reports whether text starts with a mapping key, and returns the key and what follows its colon.
func (p *parser) splitKey(idx int, text string) (key, rest string, ok bool) {
	if text == "" {
		return "", "", false
	}
	switch text[0] {
	case '"', '\'':
		k, after := p.quoted(idx, text)
		after = strings.TrimLeft(after, " ")
		if after == ":" || strings.HasPrefix(after, ": ") {
			return k, after[1:], true
		}
		return "", "", false
	case '?':
		if text == "?" || strings.HasPrefix(text, "? ") {
			p.fail(idx, "complex mapping keys are not supported")
		}
	case '&', '*', '!':
		p.fail(idx, "anchors, aliases and tags are not supported")
	case '[', '{', '|', '>', '%', '@', '`', '#', ',':
		return "", "", false
	}
	end := strings.Index(text, ": ")
	if end < 0 {
		if !strings.HasSuffix(text, ":") {
			return "", "", false
		}
		end = len(text) - 1
	}
	k := text[:end]
	if strings.Contains(k, " #") {
		return "", "", false
	}
	return strings.TrimRight(k, " "), text[end+1:], true
}

// quoted reads a single- or double-quoted scalar that starts text and ends on the same line.
func (p *parser) quoted(idx int, text string) (value, rest string) {
	q := text[0]
	var b strings.Builder
	for i := 1; i < len(text); i++ {
		c := text[i]
		switch {
		case q == '\'' && c == '\'':
			if i+1 < len(text) && text[i+1] == '\'' {
				b.WriteByte('\'')
				i++
				continue
			}
			return b.String(), text[i+1:]
		case q == '"' && c == '\\':
			if i+1 >= len(text) {
				p.fail(idx, "a double-quoted scalar continued on the next line is not supported")
			}
			i++
			switch text[i] {
			case 'n':
				b.WriteByte('\n')
			case 't':
				b.WriteByte('\t')
			case '\\', '"', '/':
				b.WriteByte(text[i])
			default:
				// YAML gives \a, \e, \x, \u, \N, \_ and the rest other meanings; refuse them rather than misread them.
				p.fail(idx, "the escape \\%c is not supported", text[i])
			}
		case q == '"' && c == '"':
			return b.String(), text[i+1:]
		default:
			b.WriteByte(c)
		}
	}
	p.fail(idx, "a quoted scalar continued on the next line is not supported")
	return "", ""
}

func (p *parser) expectEnd(idx int, rest string) {
	r := strings.TrimLeft(rest, " ")
	if r != "" && !strings.HasPrefix(r, "#") {
		p.fail(idx, "unexpected text %q after a value", r)
	}
}

// inline reads a value that sits entirely on line idx: a scalar, or a one-line flow sequence or mapping of scalars.
func (p *parser) inline(idx int, s string) *node {
	switch s[0] {
	case '&', '*', '!':
		p.fail(idx, "anchors, aliases and tags are not supported")
	case '%', '@', '`':
		p.fail(idx, "a plain scalar may not start with %q", s[0])
	case '"', '\'':
		v, rest := p.quoted(idx, s)
		p.expectEnd(idx, rest)
		return &node{kind: scalarNode, value: v, line: idx + 1}
	case '[':
		n, rest := p.flow(idx, s[1:], ']')
		p.expectEnd(idx, rest)
		return n
	case '{':
		n, rest := p.flow(idx, s[1:], '}')
		p.expectEnd(idx, rest)
		return n
	}
	v := s
	if i := strings.Index(v, " #"); i >= 0 {
		v = v[:i]
	}
	return &node{kind: scalarNode, value: strings.TrimRight(v, " "), line: idx + 1}
}

// flow reads the items of a one-line flow collection after its opening bracket, up to the closing one.
func (p *parser) flow(idx int, s string, closer byte) (*node, string) {
	n := &node{kind: seqNode, line: idx + 1}
	if closer == '}' {
		n = &node{kind: mapNode, vals: map[string]*node{}, line: idx + 1}
	}
	scalar := func(t string) (string, string) {
		t = strings.TrimLeft(t, " ")
		if t == "" {
			p.fail(idx, "a flow collection continued on the next line is not supported")
		}
		switch t[0] {
		case '"', '\'':
			return p.quoted(idx, t)
		case '[', '{':
			p.fail(idx, "nested flow collections are not supported")
		case '&', '*', '!':
			p.fail(idx, "anchors, aliases and tags are not supported")
		}
		end := strings.IndexAny(t, ",]}:")
		if end < 0 {
			p.fail(idx, "a flow collection continued on the next line is not supported")
		}
		if t[end] == ':' && closer == ']' {
			p.fail(idx, "mappings inside a flow sequence are not supported")
		}
		return strings.TrimRight(t[:end], " "), t[end:]
	}
	rest := strings.TrimLeft(s, " ")
	if strings.HasPrefix(rest, string(closer)) {
		return n, rest[1:]
	}
	for {
		v, r := scalar(rest)
		if closer == '}' {
			r = strings.TrimLeft(r, " ")
			if !strings.HasPrefix(r, ":") {
				p.fail(idx, "expected ':' in a flow mapping")
			}
			val, r2 := scalar(r[1:])
			if n.hasKeyFold(v) {
				p.fail(idx, "duplicate key %q (keys are compared ignoring case)", v)
			}
			n.keys = append(n.keys, v)
			n.vals[v] = &node{kind: scalarNode, value: val, line: idx + 1}
			r = r2
		} else {
			n.items = append(n.items, &node{kind: scalarNode, value: v, line: idx + 1})
		}
		r = strings.TrimLeft(r, " ")
		switch {
		case strings.HasPrefix(r, ","):
			rest = r[1:]
		case strings.HasPrefix(r, string(closer)):
			return n, r[1:]
		default:
			p.fail(idx, "malformed flow collection")
		}
	}
}
