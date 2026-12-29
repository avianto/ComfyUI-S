"""Fix the packaged Nodes 2.0 comparison widget shared by core and rgthree."""
from pathlib import Path
import sys

widgets = list((Path(sys.argv[1]) / "assets").glob("WidgetImageCompare-*.js"))
if len(widgets) != 1:
    sys.exit("Review the image comparison patch for this frontend version.")
widget = widgets[0]
source = widget.read_text()

# The upstream node's thumbnail can be a mask, a detailer's crop, or another
# output slot. Use it only until the comparer supplies its own execution result.
# An explicitly empty array is also authoritative (no image on this side).
old = ("function savedImages(e){let r=t.value;return r?C(n.getNodeOutputs(r)?.[e]):O}"
       "let sideImages=(e,t)=>c(()=>{let n=upstreamImages(e);return n.length?n:savedImages(t)});")
new = ("function savedImages(e){let r=t.value,i=r&&n.getNodeOutputs(r)?.[e];"
       "return Array.isArray(i)?C(i):undefined}"
       "let sideImages=(e,t)=>c(()=>savedImages(t)??upstreamImages(e));")
if source.count(old) == 1:
    widget.write_text(source.replace(old, new))
elif source.count(new) != 1:
    sys.exit("Image comparison logic changed. Recheck the frontend patch and Tools/compare-tests.")
