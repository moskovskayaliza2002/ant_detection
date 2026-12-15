# Reference pip freeze files

`pip-freeze-win.txt` and `pip-freeze-linux.txt` are the complete `pip freeze`
outputs of the machines on which the original version of the project was tested.

They are kept **for reference only**:

* they contain the whole system environment (Django, Label Studio, Jupyter, …);
* the Linux file contains packages that cannot be installed with `pip`;
* version pins are old and may conflict with a modern PyTorch.

For a real installation use [`../requirements-win.txt`](../requirements-win.txt)
(Windows) or [`../requirements-linux.txt`](../requirements-linux.txt) (Linux) and the
installers in the parent folder. The freeze files are useful when you need to
know the exact version of a library that was used at that time.
