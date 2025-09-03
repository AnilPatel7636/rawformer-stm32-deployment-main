# param_specs.py

# For any op whose “real” parameters are carried in a constant tensor
# input rather than in builtin_options, list the names (in order) of
# those fields.  We’ll then pull them out of the buffer bytes.
PARAMETERIZED_INPUT_OPS = {
    "RESHAPE": {
        "fields": ["shape"],       # second input holds the new shape
        "dtype": "int32",
    },
    "TRANSPOSE": {
        "fields": ["perm"],        # second input holds the perm array
        "dtype": "int32",
    },
    "REVERSE_V2": {
        "fields": ["axes"],        # second input holds the axes array
        "dtype": "int32",
    },
    "TILE": {
        "fields": ["multiples"],   # second input holds the multiples array
        "dtype": "int32",
    },
    # GATHER and MIRROR_PAD carry their params in builtin_options, not in
    # a constant-tensor input, so we don’t list them here.  They’ll be
    # handled by the normal builtin_options path.
}
