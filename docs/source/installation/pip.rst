Installation
============

Make sure your pip is linked to Python 3.10 or newer; you may need to use
``pip3`` instead.

PyPI
----

Install with pip by

`pip install aspired`

see more at `PyPI <https://pypi.org/project/aspired/>`_.


Github
------

To install the stable version on the main branch, use

`pip install git+https://github.com/cylammarco/ASPIRED.git`

or the development branch with

`pip install git+https://github.com/cylammarco/ASPIRED.git@dev-0.6.X`.

Installing from source compiles the required ``aspired._extraction`` C99
extension and requires a C compiler (such as GCC, Clang, or MSVC);
installation fails if compilation fails. ``pip`` installs the NumPy build
headers automatically via ``pyproject.toml``.

See more at the `GitHub <https://github.com/cylammarco/ASPIRED>`_ page.
