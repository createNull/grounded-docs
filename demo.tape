# Records docs/demo.gif: a question that needs two sections, one that the documentation does not
# answer, and what changed between two versions. The answers are real, only the waits are cut.
#
# Run it in this folder, with v1 and v2 indexed and the models of `gdocs ask` installed:
#   vhs demo.tape
# It needs vhs (https://github.com/charmbracelet/vhs) and ffmpeg.

Output docs/demo.gif
Require uv

Set Shell bash
Set FontSize 18
Set Width 1320
Set Height 540
Set Padding 24
Set TypingSpeed 30ms

Type `uv run gdocs ask "When were audit logs introduced, and how long does the Business tier keep them?" --version v1`
Enter
Sleep 1.5
Hide
Wait@180s
Show
Sleep 9

Hide
Type "clear"
Enter
Show
Type `uv run gdocs ask "How much does Ferrycast cost per million events?" --version v1`
Enter
Sleep 1.5
Hide
Wait@180s
Show
Sleep 5

Hide
Type "clear"
Enter
Show
Type "uv run gdocs diff --from v1 --to v2"
Enter
Sleep 1.5
Hide
Wait@60s
Show
Sleep 8
