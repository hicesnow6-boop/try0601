"""
projection_renderer.py
======================
OpenGL-based renderer that produces a projector-view image of the Stanford Bunny.

Coordinate system notes
-----------------------
OpenCV / camera frame:
    X right, Y down, Z forward (into scene)

OpenGL / NDC frame:
    X right, Y up, Z backward (out of screen, right-hand)

Conversion from OpenCV camera frame to OpenGL camera frame:
    Flip Y and Z axes:  P_gl = diag(1, -1, -1) @ P_cv

This is absorbed into the modelview matrix so the projection matrix is built
purely from the projector intrinsics.

Projection matrix derivation
-----------------------------
Given camera intrinsics  fx, fy, cx, cy  and clip planes  near, far:

    The standard pinhole projection maps a 3-D point P = (X, Y, Z) to
    image pixel  (u, v) = (fx*X/Z + cx,  fy*Y/Z + cy).

    OpenGL's glFrustum defines a projection matrix that maps the view-frustum
    to the NDC cube [-1,1]^3.  We can derive equivalent parameters from the
    intrinsics and the sensor (projector) resolution (W, H):

        left   = -cx          * near / fx
        right  = (W - cx)     * near / fx
        bottom = -(H - cy)    * near / fy    # note: bottom < 0  (Y-down → Y-up flip)
        top    =  cy          * near / fy

    Then glFrustum(left, right, bottom, top, near, far) gives the correct
    projection matrix.  See Eq. (5) in:
        Ye and Patron, "Direct least-squares fitting ...", CVPR 2016.
"""

from __future__ import annotations

import math
import numpy as np
import cv2

import pygame
from pygame.locals import DOUBLEBUF, OPENGL

from OpenGL.GL import (
    glClear, glClearColor, glEnable, glDisable,
    glMatrixMode, glLoadMatrixd, glLoadIdentity,
    glBegin, glEnd, glVertex3fv, glColor3f,
    glPolygonMode, glLineWidth, glReadPixels,
    glViewport, glFrustum,
    GL_COLOR_BUFFER_BIT, GL_DEPTH_BUFFER_BIT,
    GL_DEPTH_TEST, GL_LIGHTING,
    GL_MODELVIEW, GL_PROJECTION,
    GL_FRONT_AND_BACK, GL_FILL, GL_LINE,
    GL_TRIANGLES, GL_UNSIGNED_BYTE, GL_BGR,
)
from OpenGL.GLU import gluLookAt

from utils.obj_loader import load_obj


class ProjectionRenderer:
    """
    Renders the Bunny model from the projector's point of view.

    Parameters
    ----------
    config : dict
        Parsed config.yaml. Relevant keys:
          - projector_width / projector_height
          - projector_matrix
          - R_cam2proj, t_cam2proj
          - bunny_translation, bunny_rotation_euler
          - bunny_obj_path
    near : float
        Near clipping plane (metres).
    far : float
        Far clipping plane (metres).
    """

    NEAR = 0.01   # 1 cm
    FAR  = 10.0   # 10 m

    def __init__(self, config: dict):
        self._W: int = config["projector_width"]
        self._H: int = config["projector_height"]

        # Projector intrinsics
        P = np.array(config["projector_matrix"], dtype=np.float64)
        self._fx = P[0, 0]
        self._fy = P[1, 1]
        self._cx = P[0, 2]
        self._cy = P[1, 2]

        # Camera → Projector extrinsics as 4×4
        R_cp = np.array(config["R_cam2proj"], dtype=np.float64)
        t_cp = np.array(config["t_cam2proj"], dtype=np.float64).reshape(3, 1)
        self._T_cam2proj = _Rt_to_mat4(R_cp, t_cp)

        # Bunny → Board fixed transform
        tx, ty, tz = config["bunny_translation"]
        rx, ry, rz = [math.radians(a) for a in config["bunny_rotation_euler"]]
        self._T_bunny2board = _euler_xyz_to_mat4(rx, ry, rz, tx, ty, tz)

        # Load mesh
        obj_path: str = config["bunny_obj_path"]
        self._vertices, self._faces = load_obj(obj_path)

        # Initialise pygame + OpenGL window
        self._init_gl()

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def render_frame(
        self,
        rvec: np.ndarray,
        tvec: np.ndarray,
    ) -> np.ndarray:
        """
        Render the Bunny from the projector's viewpoint.

        Parameters
        ----------
        rvec : (3,1) board→camera rotation vector (from solvePnP)
        tvec : (3,1) board→camera translation (metres)

        Returns
        -------
        np.ndarray  shape (H, W, 3), dtype uint8, BGR — projector frame
        """
        # ---- 1. Build transformation chain --------------------------------
        # board → camera  (OpenCV convention, Y-down)
        R_b2c, _ = cv2.Rodrigues(rvec)
        T_board2cam = _Rt_to_mat4(R_b2c, tvec)

        # bunny → camera
        T_bunny2cam = T_board2cam @ self._T_bunny2board

        # bunny → projector  (still in OpenCV/Y-down frame)
        T_bunny2proj_cv = self._T_cam2proj @ T_bunny2cam

        # Convert to OpenGL frame (flip Y and Z of the camera axes)
        #   P_gl = F @ P_cv  where F = diag(1, -1, -1, 1)
        F = np.diag([1.0, -1.0, -1.0, 1.0])
        T_bunny2proj_gl = F @ T_bunny2proj_cv

        # ---- 2. Set OpenGL matrices ----------------------------------------
        glMatrixMode(GL_PROJECTION)
        glLoadMatrixd(self._proj_matrix_gl.T)   # OpenGL is column-major

        glMatrixMode(GL_MODELVIEW)
        glLoadMatrixd(T_bunny2proj_gl.T)         # column-major

        # ---- 3. Render --------------------------------------------------------
        glClearColor(0.0, 0.0, 0.0, 1.0)
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)

        self._draw_bunny()

        # ---- 4. Read pixels --------------------------------------------------
        # glReadPixels returns rows bottom-to-top; flip to get top-to-bottom
        raw = glReadPixels(0, 0, self._W, self._H, GL_BGR, GL_UNSIGNED_BYTE)
        img = np.frombuffer(raw, dtype=np.uint8).reshape(self._H, self._W, 3)
        img = np.flipud(img).copy()

        pygame.display.flip()
        return img

    def close(self) -> None:
        """Destroy the OpenGL window and quit pygame."""
        pygame.quit()

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _init_gl(self) -> None:
        """Create pygame window and set up persistent OpenGL state."""
        pygame.init()
        pygame.display.set_caption("Projector Output")
        pygame.display.set_mode(
            (self._W, self._H), DOUBLEBUF | OPENGL
        )

        glViewport(0, 0, self._W, self._H)
        glEnable(GL_DEPTH_TEST)
        glDisable(GL_LIGHTING)

        # Pre-compute the projection matrix from projector intrinsics
        # (see module docstring for derivation)
        n = self.NEAR
        f = self.FAR
        left   = -self._cx            * n / self._fx
        right  =  (self._W - self._cx) * n / self._fx
        bottom = -(self._H - self._cy) * n / self._fy   # Y-axis flip accounted
        top    =   self._cy            * n / self._fy

        # Build the 4×4 glFrustum matrix explicitly so we can store it.
        #
        #  glFrustum(l, r, b, t, n, f) produces:
        #
        #   [ 2n/(r-l)      0      (r+l)/(r-l)      0        ]
        #   [    0      2n/(t-b)   (t+b)/(t-b)      0        ]
        #   [    0          0     -(f+n)/(f-n)  -2fn/(f-n)   ]
        #   [    0          0          -1            0        ]
        #
        rl = right - left
        tb = top - bottom
        fn = f - n
        self._proj_matrix_gl = np.array([
            [2*n/rl,      0,   (right+left)/rl,          0     ],
            [     0,  2*n/tb,  (top+bottom)/tb,          0     ],
            [     0,      0,      -(f+n)/fn,     -2*f*n/fn     ],
            [     0,      0,          -1,               0     ],
        ], dtype=np.float64)

    def _draw_bunny(self) -> None:
        """Draw the Bunny mesh (filled green + white wireframe overlay)."""
        verts = self._vertices
        faces = self._faces

        # --- Filled pass (solid green) ---
        glPolygonMode(GL_FRONT_AND_BACK, GL_FILL)
        glColor3f(0.1, 0.8, 0.2)
        glBegin(GL_TRIANGLES)
        for face in faces:
            for idx in face:
                glVertex3fv(verts[idx])
        glEnd()

        # --- Wireframe overlay (bright green) ---
        glPolygonMode(GL_FRONT_AND_BACK, GL_LINE)
        glLineWidth(1.0)
        glColor3f(0.0, 1.0, 0.0)
        glBegin(GL_TRIANGLES)
        for face in faces:
            for idx in face:
                glVertex3fv(verts[idx])
        glEnd()

        # Restore default polygon mode
        glPolygonMode(GL_FRONT_AND_BACK, GL_FILL)


# ===========================================================================
# Module-level utility functions
# ===========================================================================

def _Rt_to_mat4(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """
    Build a 4×4 homogeneous matrix from a 3×3 rotation and 3×1 translation.
    """
    M = np.eye(4, dtype=np.float64)
    M[:3, :3] = R
    M[:3,  3] = t.ravel()
    return M


def _euler_xyz_to_mat4(
    rx: float, ry: float, rz: float,
    tx: float, ty: float, tz: float,
) -> np.ndarray:
    """
    Build a 4×4 transform from XYZ extrinsic Euler angles (radians) and
    translation (metres).  Rotation order: Rz @ Ry @ Rx  (XYZ extrinsic =
    ZYX intrinsic).
    """
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)

    Rx = np.array([[1,  0,   0 ],
                   [0,  cx, -sx],
                   [0,  sx,  cx]], dtype=np.float64)
    Ry = np.array([[ cy, 0, sy],
                   [  0, 1,  0],
                   [-sy, 0, cy]], dtype=np.float64)
    Rz = np.array([[cz, -sz, 0],
                   [sz,  cz, 0],
                   [ 0,   0, 1]], dtype=np.float64)

    R = Rz @ Ry @ Rx
    return _Rt_to_mat4(R, np.array([tx, ty, tz]))
