"""Convenience runner for the SVR module."""
import sys
from models import svr


def main():
    # forward to the module CLI
    svr.__name__ == '__main__'
    # Use module's argparse by invoking its ifmain block via runpy
    import runpy
    runpy.run_module('models.svr', run_name='__main__')


if __name__ == '__main__':
    main()
