The output of a command can go to a file or to another program on Windows too: `morphogen models
> models.txt` stopped at the first sign that its code page lacks (`∨`, `σ`), which is now printed
`?`. A command whose output goes to a program that stops reading (`morphogen models | head`) ends
without the message of a broken pipe.
