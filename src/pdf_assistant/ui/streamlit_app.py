"""Streamlit application entry point for installed PDF Assistant packages."""

import runpy

# Executed by Streamlit only. The compatibility module is a top-level
# py-module in the package metadata, keeping the source UI runnable while
# the package migrates to src/pdf_assistant.
runpy.run_module("app", run_name="__main__", alter_sys=True)
