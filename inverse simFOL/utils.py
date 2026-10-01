def unique(seq):

    return list(dict.fromkeys(seq))


def get_block(x, name, offsets):

    s, e = offsets[name]

    return x[s:e]


def set_block(x, offsets, key, new_block):

    s, e = offsets[key]

    x[s:e] = new_block
