def _lookup(module, key, match_object):
    for path, child in module.named_modules():
        if match_object:
            if child is key:
                return path
        elif path == key:
            return child
    raise ValueError(f"Cannot find op {key} in module {module}")


def get_op_by_name(module, op_name):
    return _lookup(module, op_name, False)


def get_op_name(module, op):
    return _lookup(module, op, True)


def set_op_by_name(layer, name, new_module):
    *parents, leaf = name.split(".")
    for part in parents:
        layer = layer[int(part)] if part.isdigit() else getattr(layer, part)
    setattr(layer, leaf, new_module)


def append_str_prefix(x, prefix):
    if isinstance(x, (tuple, list)):
        items = [append_str_prefix(item, prefix) for item in x]
        return tuple(items) if isinstance(x, tuple) else items
    return prefix + x if isinstance(x, str) else x
