"""Execute the report notebooks in-process, retaining output for GitHub previews.

These notebooks contain plain Python. Running in-process also works on hosts
that restrict local Jupyter sockets. Exceptions fail the build.
"""
import contextlib
import io
import os
from pathlib import Path
import nbformat

for path in sorted(Path("notebooks").glob("*.ipynb")):
    book = nbformat.read(path, as_version=4)
    scope = {"__name__": "__main__"}
    os.environ["PORTFOLIO_ROOT"] = str(Path.cwd())
    count = 0
    for cell in book.cells:
        if cell.cell_type == "code":
            count += 1
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                exec(compile(cell.source, str(path), "exec"), scope)
            cell.outputs = [nbformat.v4.new_output("stream", name="stdout", text=output.getvalue())]
            cell.execution_count = count
    nbformat.validate(book)
    nbformat.write(book, path)
