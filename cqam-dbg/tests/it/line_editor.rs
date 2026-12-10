//! The line editor's keys, apart from the terminal (line mode's prompt).

use cqam_dbg::line_editor::{Action, Edit, Input};
use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};

/// Type `keys` into a new line with `history`: what the last key did, the
/// line, and the cursor.
fn typed(keys: &[KeyEvent], history: &[&str]) -> (Action, String, usize) {
    let history: Vec<String> = history.iter().map(|s| s.to_string()).collect();
    let mut edit = Edit::default();
    let mut last = Action::Edit;
    for key in keys {
        last = edit.key(*key, &history);
    }
    (last, edit.text(), edit.cursor())
}

fn chars(text: &str) -> Vec<KeyEvent> {
    text.chars().map(|c| key(KeyCode::Char(c))).collect()
}

fn key(code: KeyCode) -> KeyEvent {
    KeyEvent::new(code, KeyModifiers::NONE)
}

fn ctrl(c: char) -> KeyEvent {
    KeyEvent::new(KeyCode::Char(c), KeyModifiers::CONTROL)
}

/// `chars(text)` followed by `rest`.
fn then(text: &str, rest: &[KeyEvent]) -> Vec<KeyEvent> {
    chars(text).into_iter().chain(rest.iter().copied()).collect()
}

#[test]
fn enter_gives_the_line() {
    let (action, ..) = typed(&then("print r2", &[key(KeyCode::Enter)]), &[]);
    assert_eq!(action, Action::Done(Input::Line("print r2".into())));
}

#[test]
fn the_cursor_moves_and_text_goes_in_where_it_is() {
    let keys = then("lst", &[key(KeyCode::Left), key(KeyCode::Left)]);
    let keys = [keys, chars("i")].concat();
    assert_eq!(typed(&keys, &[]).1, "list");
    let keys = then("ist", &[ctrl('a')]);
    let (_, text, cursor) = typed(&[keys, chars("l")].concat(), &[]);
    assert_eq!((text.as_str(), cursor), ("list", 1));
    let keys = then("lis", &[key(KeyCode::Home), ctrl('e')]);
    assert_eq!(typed(&[keys, chars("t")].concat(), &[]).1, "list");
    let keys = then("ab", &[ctrl('b'), ctrl('b'), ctrl('b'), ctrl('f'), key(KeyCode::Right)]);
    assert_eq!(typed(&keys, &[]).2, 2, "the cursor stays inside the line");
}

#[test]
fn keys_delete_characters_words_and_ends() {
    let backspaces = then("print r99", &[key(KeyCode::Backspace), ctrl('h')]);
    assert_eq!(typed(&backspaces, &[]).1, "print r");
    let delete = then("xlist", &[key(KeyCode::Home), key(KeyCode::Delete)]);
    assert_eq!(typed(&delete, &[]).1, "list");
    let ctrl_d = then("xlist", &[ctrl('a'), ctrl('d')]);
    assert_eq!(typed(&ctrl_d, &[]), (Action::Edit, "list".into(), 0));
    let to_start = then("bogus list", &[key(KeyCode::Left); 4]);
    assert_eq!(typed(&[to_start, vec![ctrl('u')]].concat(), &[]).1, "list");
    let to_end = then("list bogus", &[key(KeyCode::Left); 6]);
    assert_eq!(typed(&[to_end, vec![ctrl('k')]].concat(), &[]).1, "list");
    let word = then("break  loop  ", &[ctrl('w')]);
    assert_eq!(typed(&word, &[]).1, "break  ");
}

#[test]
fn up_and_down_walk_the_history_and_come_back() {
    let history = ["step", "print r2"];
    let (_, text, cursor) = typed(&[key(KeyCode::Up)], &history);
    assert_eq!((text.as_str(), cursor), ("print r2", 8));
    assert_eq!(typed(&[key(KeyCode::Up); 3], &history).1, "step", "the oldest stays");
    let back = then("li", &[key(KeyCode::Up), key(KeyCode::Up), ctrl('n'), ctrl('n')]);
    assert_eq!(typed(&back, &history).1, "li", "the line typed comes back");
    assert_eq!(typed(&[ctrl('p')], &[]).1, "", "no history");
}

#[test]
fn ctrl_c_discards_and_ctrl_d_ends_on_an_empty_line() {
    assert_eq!(typed(&then("oops", &[ctrl('c')]), &[]).0, Action::Done(Input::Cancelled));
    assert_eq!(typed(&[ctrl('d')], &[]).0, Action::Done(Input::Eof));
    assert_eq!(typed(&then("x", &[ctrl('d')]), &[]).0, Action::Edit, "not on a line");
}
