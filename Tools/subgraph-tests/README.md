Random tests for links and subgraphs, run in the editor page in WebKit (the app's engine), without sampling.

1. Start a test server on port 8197 (own --data folder, --web web, --frontend ..., --input folder with the template JSON files).
2. `swiftc -swift-version 5 run.swift -o run`
3. Replace SEED, FILES (["name.json"]), RUNS, __VUE__ (true = Nodes 2.0) and `OPS??` (`null??` = random) in the script, then `./run script.js`.

pack_unpack.js: pack, unpack, reload, undo/redo, tab switch, rewiring, reroutes, promoted widgets; compares all links that reach the server.
growing_inputs.js: replacing, pulling and swapping cables on nodes with growing image inputs, in and outside subgraphs.
`bad` must be 0.
short_drags.js: pulls the prompt cable of the Qwen 2.1 edit template by a few pixels (template JSON in --input); under 40 pixels it must stay ("ok"), -60 unplugs it.
drop_on_text.js: drops a subgraph's empty input on fields of the node (Nodes 2.0); every line must say CONNECTED and nowlinked = the field's name.
run_mouse.swift + mouse_connect.js: the same with real mouse events (NSEvent; PORT as environment variable), set __VUE__; drags a subgraph's empty input onto the prompt field.
mouse_dots.js (with run_mouse): drops the empty input on and next to the dots; only the -60 line may stay empty.

Run `./run mask_smoothing.js` without substitutions against a disposable test server
with the bundled inpaint detailer template and example image. It writes mask images
to the test input folder. No SAM model is required. Expect `PASS mask smoothing`.

Run `./run mask_brush.js` in the same disposable setup. It draws on both layers,
checks the Undo and Redo buttons, and samples original and painted pixels.
It also switches brushes and eraser targets and verifies that erasing
overlapping strokes leaves the other layer unchanged.
It checks the two color rows and the label spacing for paint bucket and color selection.
Expect `PASS mask/RGB history`. The standalone runner uses the browser fallback.
For AppKit, also check the Mac app's slider positions when resizing, switching tools,
scrolling the panel, and closing the editor.

Run `./run group_layers.js` with a disposable editor and no input files.
It drags a group twice and checks the WebKit layer hints for collapsed,
expanded and unrelated nodes. Expect `PASS group layers`.
