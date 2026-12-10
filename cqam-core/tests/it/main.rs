//! cqam-core's integration tests, linked as one test binary. Cargo builds
//! each file directly under tests/ as a program of its own: a link per
//! file and, on macOS, a check of each new executable on its first run.
//! A new test file goes here, as a module.

mod case_insensitive;
mod instruction_tests;
mod kernel_ranges;
mod lru;
mod memory_tests;
mod opcode_tests;
mod operand_register_files;
mod parser_tests;
mod props;
mod qpreps_parser_tests;
mod reference_tables;
mod register_tests;
mod symbols;
mod tag_tests;
