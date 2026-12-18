"""Classical (non-learned) image processing for biomedical images.

One module per stage, in pipeline order:
data -> intensity -> filtering -> thresholding -> morphology -> measurement
-> pipeline -> reporting. `metrics` and `visualisation` support every stage.
"""
