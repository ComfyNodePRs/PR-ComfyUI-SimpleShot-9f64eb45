# -*- coding: utf-8 -*-
"""SimpleShot — ComfyUI workflows that run the first time.

One pack to install, no second dependency: every node here is built on ComfyUI
core alone. Install this, open the workflow, let ComfyUI fetch the models, press
Run.
"""
from .simpleshot import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

WEB_DIRECTORY = None
__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
