# Hierarchize - interactive PDF and hierarchical outline editor

## Set up Hierarchize

Hierarchize is a local desktop editor for turning highlighted PDF sentences into an editable outline.

### Windows

Install 64-bit Python 3.12 with Tcl/Tk enabled. From the repository root, run these PowerShell commands once. If the Python launcher is unavailable, replace `py -3.12` with the path to your Python 3.12 interpreter.

```powershell
cd Hierarchize
py -3.12 -m venv .venv-editor
.\.venv-editor\Scripts\python.exe -m pip install -r requirements-editor.txt
```

Double-click **Hierarchize.exe** in that folder to open the editor. You can also run `.\.venv-editor\Scripts\python.exe outline_editor.py` from the same folder. The executable uses the adjacent Python environment.

### Linux and macOS

Use a writable checkout and create the virtual environment on the machine where you will run the editor. You need Python 3.10 or newer with Tk and a graphical desktop. On Ubuntu or Debian, install `python3-venv` and `python3-tk` if needed. On macOS, the Python 3.12 installer from python.org includes Tk. Run `python3 -m tkinter` to check that a test window opens, then close it.

From the repository root, run:

```sh
cd Hierarchize
python3 -m venv .venv-editor
.venv-editor/bin/python -m pip install -r requirements-editor.txt
chmod +x Hierarchize.command
./Hierarchize.command
```

On macOS you can subsequently double-click **Hierarchize.command** in Finder. On Linux, run `./Hierarchize.command` from the app folder. Both accept an optional PDF path. macOS also supports Control-click to copy a segment and Command+Return to save a node edit.

### Using the editor

Choose **Open PDF** to begin, or **Open summary** to resume an existing Markdown, JSON, or XMind outline. A sample paper is in `Hierarchize/examples/`. Drag a highlighted sentence to a row to add a child, to its upper or lower edge to add a sibling, to **Append** to extend its text, or to **Replace** to swap its sentence while keeping its children.

Hierarchize writes automatic working copies to `Hierarchize/outlines/` and gives each editing session its own filename. Use **Open summary** to reopen one. **Save summary as** starts in the same folder and lets you choose a filename, format, and destination.

JSON exports follow the `maps/` format. The paper title is the root key, each sentence is a key under its parent, and each leaf has the value `{}`. Siblings must have distinct text for JSON export. Working copies preserve source links, folding state, and duplicate siblings.
