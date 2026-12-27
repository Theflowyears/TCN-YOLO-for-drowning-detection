"""Research-only local flow in a common image coordinate system."""
from .motion import motion_patch, motion_descriptor

PROFILE='local_flow_current_anchor_v1'


def anchored_descriptor(current_frame, box, previous_frame=None, gap=3.):
    """Use only the current observed box to sample both frames; no predicted pixels."""
    current=motion_patch(current_frame,box)
    if current is None:
        return None
    if previous_frame is not None and current_frame.shape!=previous_frame.shape:
        raise ValueError('image geometry changed')
    previous=motion_patch(previous_frame,box) if previous_frame is not None else None
    return motion_descriptor(current,previous,gap)
