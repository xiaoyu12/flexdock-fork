#!/usr/bin/python3
# Metadata and dependencies now live in pyproject.toml ([project]).
# This shim exists only so legacy `python setup.py develop` invocations and
# non-PEP-517 tooling keep working; setuptools reads pyproject.toml for
# everything. Declaring name/version/packages here too would conflict with it.

from setuptools import setup

setup()
