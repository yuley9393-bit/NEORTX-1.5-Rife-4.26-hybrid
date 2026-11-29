# patch_neorife_nogate.py
import onnx

src = r"vs-plugins\models\55ai\NeoRIFE_v1_5_fp16.onnx"
dst = r"vs-plugins\models\55ai\NeoRIFE_v1_5_fp16_nogate.onnx"

m = onnx.load(src)
g = m.graph

where_node = next(n for n in g.node if n.name == "/Where")
interp_tensor = where_node.input[2]  # '/Slice_11_output_0'
out_name = where_node.output[0]      # 'output'
assert interp_tensor == "/Slice_11_output_0" and out_name == "output"

g.node.remove(where_node)
for n in g.node:
    for i, o in enumerate(n.output):
        if o == interp_tensor:
            n.output[i] = out_name

producer = {o: n for n in g.node for o in n.output if o}
kept = set()
stack = [o.name for o in g.output]
while stack:
    t = stack.pop()
    n = producer.get(t)
    if n is not None and id(n) not in kept:
        kept.add(id(n))
        stack.extend(x for x in n.input if x)

pruned_nodes = [n for n in g.node if id(n) in kept]
removed = len(g.node) - len(pruned_nodes)
del g.node[:]
g.node.extend(pruned_nodes)

used = {o.name for o in g.output}
for n in g.node:
    used.update(x for x in n.input if x)

kept_inits = [i for i in g.initializer if i.name in used]
del g.initializer[:]
g.initializer.extend(kept_inits)

kept_vi = [v for v in g.value_info if v.name in used]
del g.value_info[:]
g.value_info.extend(kept_vi)

onnx.checker.check_model(m)
onnx.save(m, dst)
print(f"Saved {dst} (removed /Where + {removed} dead gate nodes)")