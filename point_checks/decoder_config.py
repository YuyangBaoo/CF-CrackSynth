"""Names of the routes in the post-decoder comparison. No checkpoint is imported."""

TAG = "both-128-0"
ROLE = "decoder"
METHODS = ("dec_direct", "dec_split", "dec_image", "dec_blend", "late", "late_half")
AUDITED = ("dec_split", "late", "late_half")
