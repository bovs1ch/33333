# list_cams.py
from pygrabber.dshow_graph import FilterGraph
g = FilterGraph()
print("DirectShow devices:")
for i, name in enumerate(g.get_input_devices()):
    print(f"{i}: {name}")
