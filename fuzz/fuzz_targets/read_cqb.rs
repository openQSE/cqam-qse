//! Any bytes are read as a .cqb image or refused, and the words of an image
//! that reads decode or are refused.

#![no_main]

use std::io::Cursor;

use cqam_as::binary::read_cqb;
use cqam_core::opcode::decode;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    if let Ok(image) = read_cqb(&mut Cursor::new(data)) {
        for word in image.code {
            let _ = decode(word);
        }
    }
});
