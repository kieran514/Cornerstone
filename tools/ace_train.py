"""Niantic's train_single_scene, unchanged except that buffer.py no longer copies the whole buffer (5.7 GB for 581 photos) just to log its size."""
import dataclasses, runpy, sys, types
import ace_g.buffer as b
shim = types.ModuleType("dataclasses"); shim.__dict__.update(dataclasses.__dict__)
shim.asdict = lambda o, **k: {f.name: getattr(o, f.name) for f in dataclasses.fields(o)}
b.dataclasses = shim
sys.argv = sys.argv[:1] + sys.argv[1:]; runpy.run_module("ace_g.train_single_scene", run_name="__main__", alter_sys=True)
