# Demo GIF for the README "Try it in 30 seconds" block. Regenerate from the repo root:
#   cargo build --locked --release
#   # put the v3 Rust checkpoint and a rust-only index.json under .tmp/try-root
#   # (same commands as the README block, with root=.tmp/try-root)
#   vhs assets/demo.tape
# A tape string cannot hold both quote kinds, so long commands are typed as several
# Type segments; each segment keeps typing the same prompt line until Enter.
Output assets/demo.gif

Set Shell "zsh"
Set FontSize 15
Set Width 1100
Set Height 460
Set Padding 20
Set Theme "Catppuccin Mocha"
Set TypingSpeed 10ms

Hide
Type 'export PATH="$PWD/target/release:$PATH" root="$PWD/.tmp/try-root" PS1="$ "'
Enter
Sleep 200ms
Type "clear"
Enter
Sleep 300ms
Show

Type "eg-judge --model "
Type '"$root"'
Type " similarity --language rust --text-a 'fn is_blank(s: &str) -> bool { s.trim().is_empty() }' --text-b 'fn is_blank(input: &str) -> bool { input.trim().len() == 0 }'"
Enter
Sleep 18s

Type "eg-judge --model "
Type '"$root"'
Type " similarity --language rust --text-a 'fn escape_name(name: &str) -> String { name.replace("
Type "'-'"
Type ", "
Type '"_"'
Type ") }' --text-b 'fn is_blank(s: &str) -> bool { s.trim().is_empty() }'"
Enter
Sleep 2.5s

Type "eg-judge --model "
Type '"$root"'
Type " similarity --language rust --text-a 'fn escape_name(name: &str) -> String { name.replace("
Type "'-'"
Type ", "
Type '"_"'
Type ") }' --text-b 'fn escape_name(name: &str) -> String { name.replace("
Type "'+'"
Type ", "
Type '"_"'
Type ") }'"
Enter
Sleep 2.5s
