"""Single source of truth for the project's classes and how each dataset's labels map onto them.

Order matters: the index is the YOLO class id. Do not reorder after training has started.
"""

# 0-5: Open Images classes (plan 1.1); 6-13: Objects365 classes (plan 1.5).
CLASSES = [
    "glasses", "hat", "scarf", "watch", "headphones", "pen",
    "key", "wallet", "mask", "bracelet", "slippers", "ring", "charger", "globe",
]
OI_CLASSES = CLASSES[:6]
O365_NEW_CLASSES = CLASSES[6:]
CLASS_ID = {c: i for i, c in enumerate(CLASSES)}

# Open Images display name -> our class. Sunglasses merge into glasses (plan 1.1).
OI_TO_OURS = {
    "Glasses": "glasses", "Sunglasses": "glasses",
    "Hat": "hat", "Cowboy hat": "hat", "Fedora": "hat", "Sombrero": "hat", "Sun hat": "hat",
    "Scarf": "scarf", "Watch": "watch", "Headphones": "headphones", "Pen": "pen",
}

# Objects365 category -> our class. The first five keep labels complete for our Open Images classes
# on Objects365 images; Objects365 has no scarf category.
O365_TO_OURS = {
    "Glasses": "glasses", "Hat": "hat", "Watch": "watch", "Pen/Pencil": "pen", "Head Phone": "headphones",
    "Key": "key", "Wallet/Purse": "wallet", "Mask": "mask", "Bracelet": "bracelet",
    "Slippers": "slippers", "Ring": "ring", "Converter": "charger", "Globe": "globe",
}

# Classes a dataset cannot label (objects of these classes in its images have no box).
UNLABELED_IN = {
    "openimages": O365_NEW_CLASSES,
    "objects365": ["scarf"],
}
