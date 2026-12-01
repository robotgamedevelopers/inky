//! Standalone entry point for the CPU build of the production serving cache.
#![allow(dead_code)]

pub extern crate libc;

mod block_cache;
mod blockbook;
mod blocks;
mod ikv;
mod prefix;
mod spill;

mod engine {
    // The checker extracts EXT from src/engine.rs to avoid linking Metal.
    include!("extent.rs");
}

fn main() {
    let mut args = std::env::args_os().skip(1);
    let path = args.next().expect("trace output path");
    if args.next().is_some_and(|arg| arg == "--host-trim") {
        block_cache::trace::generate_host_trim(std::path::Path::new(&path));
    } else {
        block_cache::trace::generate(std::path::Path::new(&path));
    }
}
