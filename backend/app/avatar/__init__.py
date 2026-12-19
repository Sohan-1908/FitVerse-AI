"""Avatar pipeline (option B: landmarks + parametric body, commercially safe).

capture photos -> detect (MediaPipe pose + segmentation, face mesh)
               -> measure (body proportions from silhouettes, scaled by real height)
               -> appearance (skin tone, hair colour, face texture)
               -> mesh (parametric body + user's own 3D face) -> GLB
"""
