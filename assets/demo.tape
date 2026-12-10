# Record with: vhs assets/demo.tape  (from repository root)
Output assets/demo.gif

Set Shell "bash"
Set Width 1200
Set Height 600
Set FontSize 16
Set Theme "Catppuccin Mocha"

Type "cd /workspace"
Enter
Sleep 300ms
Type "source .venv/bin/activate"
Enter
Sleep 300ms
Type "ragscore eval data/sample.jsonl --out report/"
Enter
Sleep 5s