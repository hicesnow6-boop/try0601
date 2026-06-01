"""
chessboard_tracker.py
=====================
Chessboard detection and camera-extrinsics solver.

Coordinate conventions
----------------------
  - Object points  : chessboard world frame
                     origin = top-left inner corner
                     X → column direction, Y → row direction, Z = 0 (board plane)
  - rvec / tvec    : rotation & translation from *board frame* to *camera frame*
                     i.e.  P_cam = R @ P_board + t
  - All units in metres.
"""

from __future__ import annotations

import cv2
import numpy as np


class ChessboardTracker:
    """
    Detects a chessboard pattern and solves the board-to-camera pose.

    Parameters
    ----------
    config : dict
        Parsed config.yaml. Relevant keys:
          - board_size   : [inner_cols, inner_rows]
          - square_size  : float (metres)
          - camera_matrix: 3×3 list-of-lists
          - dist_coeffs  : list of 5 coefficients
    """

    def __init__(self, config: dict):
        cols, rows = config["board_size"]
        self._board_size = (cols, rows)          # (cols, rows) as OpenCV expects
        sq = float(config["square_size"])

        # 3-D object points in chessboard frame  (Z = 0 for a flat board)
        self._obj_pts = np.zeros((cols * rows, 3), dtype=np.float32)
        for r in range(rows):
            for c in range(cols):
                self._obj_pts[r * cols + c] = [c * sq, r * sq, 0.0]

        self._K = np.array(config["camera_matrix"], dtype=np.float64)
        self._D = np.array(config["dist_coeffs"],   dtype=np.float64)

        # Sub-pixel refinement termination criteria
        self._subpix_criteria = (
            cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001
        )

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def detect(
        self, frame: np.ndarray
    ) -> tuple[bool, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
        """
        Detect chessboard corners and solve PnP.

        Parameters
        ----------
        frame : np.ndarray
            BGR image from the camera.

        Returns
        -------
        success    : bool
        rvec       : (3,1) rotation vector  (Rodrigues), board→camera, or None
        tvec       : (3,1) translation vector (metres),  board→camera, or None
        corners_2d : (N,1,2) refined image corners, or None
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # findChessboardCornersSB is more robust than findChessboardCorners
        flags = (
            cv2.CALIB_CB_EXHAUSTIVE
            | cv2.CALIB_CB_ACCURACY
            | cv2.CALIB_CB_NORMALIZE_IMAGE
        )
        found, corners = cv2.findChessboardCornersSB(gray, self._board_size, flags)

        if not found:
            return False, None, None, None

        # Sub-pixel refinement (findChessboardCornersSB already does refinement
        # internally with CALIB_CB_ACCURACY, but an extra cornerSubPix pass
        # can improve accuracy for solvePnP)
        corners_refined = cv2.cornerSubPix(
            gray, corners, (5, 5), (-1, -1), self._subpix_criteria
        )

        ok, rvec, tvec = cv2.solvePnP(
            self._obj_pts,
            corners_refined,
            self._K,
            self._D,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )

        if not ok:
            return False, None, None, None

        return True, rvec, tvec, corners_refined

    # ------------------------------------------------------------------
    # Convenience helpers
    # ------------------------------------------------------------------

    @staticmethod
    def rvec_tvec_to_matrix(rvec: np.ndarray, tvec: np.ndarray) -> np.ndarray:
        """
        Convert (rvec, tvec) to a 4×4 homogeneous transformation matrix.

        The resulting matrix T satisfies:
            P_cam_h = T @ P_board_h
        where _h denotes homogeneous coordinates.
        """
        R, _ = cv2.Rodrigues(rvec)
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = R
        T[:3,  3] = tvec.ravel()
        return T
