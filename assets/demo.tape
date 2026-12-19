# Record with: EGJUDGE_DEMO=<registry dir> vhs assets/demo.tape
# (run from the repo root after `cargo build --release`; the registry holds rust-6l + index.json)
Output assets/demo.gif

Set Shell "zsh"
Set FontSize 15
Set Width 1200
Set Height 260
Set Padding 20
Set Theme "Catppuccin Mocha"
Set TypingSpeed 25ms

Hide
Type 'export PATH="$PWD/target/release:$PATH" M="$EGJUDGE_DEMO" PS1="$ "'
Enter
Sleep 200ms
Type "clear"
Enter
Sleep 300ms
Show

Type "eg-judge --model $M similarity --text-a 'fn is_blank(s: &str) -> bool { s.trim().is_empty() }' --text-b 'fn is_blank(input: &str) -> bool { input.trim().len() == 0 }' | jq -c '{decision,similarity,latency_ms}'"
Enter
Sleep 3s

Type "eg-judge --model $M similarity --text-a 'fn is_blank(s: &str) -> bool { s.trim().is_empty() }' --text-b 'fn total(xs: &[i64]) -> i64 { xs.iter().sum() }' | jq -c '{decision,similarity,latency_ms}'"
Enter
Sleep 3s
