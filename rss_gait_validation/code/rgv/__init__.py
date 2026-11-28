"""rgv -- RSS gait validation (Protocol 1.0, 24 Nov 2026).

Three matched branches on the in-house OrbiX walking data:
  P1  gyro integration, nominal mounting C_nom
  P2  same integration + existing SSA drift removal, nominal mounting C_nom
  P3  the P2 orientations + RSS-estimated mounting C_hat = P A C_nom
All three go through the same OpenSense IMU IK and the same gait events and are compared with an external optical
gait template (WBDS overground, comfortable speed).  See rss_gait_validation/README.md.
"""
