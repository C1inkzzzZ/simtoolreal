"""Per-joint effective inertia (diagonal of the joint-space mass matrix) and head lever arm of the KUKA + Sharpa arm at
the env's default arm pose, from the URDF. Tool: point mass at the palm + offset.devlog section 32.1.

    python finetune_velocity/tools/arm_inertia.py assets/urdf/kuka_sharpa_description/iiwa14_left_sharpa_adjusted_restricted.urdf
"""
import sys
import xml.etree.ElementTree as ET
import numpy as np

URDF = sys.argv[1]
Q = dict(zip([f"iiwa14_joint_{i}" for i in range(1, 8)], [-1.571, 1.571, -0.000, 1.376, -0.000, 1.485, 1.308]))
if len(sys.argv) > 2:
    Q.update(zip([f"iiwa14_joint_{i}" for i in range(1, 8)], map(float, sys.argv[2].split(","))))
TOOL_MASS, TOOL_OFF = 0.333, 0.18  # hammer mass (dextoolbench), head ~18 cm beyond the link-7 frame along its z

def rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy*cp, cy*sp*sr - sy*cr, cy*sp*cr + sy*sr], [sy*cp, sy*sp*sr + cy*cr, sy*sp*cr - cy*sr],
                     [-sp, cp*sr, cp*cr]])

def axang(a, t):
    a = a / np.linalg.norm(a); K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K

root = ET.parse(URDF).getroot()
links = {l.get("name"): l for l in root.findall("link")}
joints = root.findall("joint")
child_of = {j.find("parent").get("link"): [] for j in joints}
for j in joints:
    child_of.setdefault(j.find("parent").get("link"), []).append(j)
parents = {j.find("child").get("link") for j in joints}
base = [n for n in links if n not in parents][0]

T = {base: (np.eye(3), np.zeros(3))}
jframes = {}
stack = [base]
while stack:
    pl = stack.pop()
    R, p = T[pl]
    for j in child_of.get(pl, []):
        o = j.find("origin")
        xyz = np.array([float(x) for x in (o.get("xyz", "0 0 0") if o is not None else "0 0 0").split()])
        r_ = [float(x) for x in (o.get("rpy", "0 0 0") if o is not None else "0 0 0").split()]
        Rj, pj = R @ rpy(*r_), p + R @ xyz
        ax = j.find("axis")
        a = np.array([float(x) for x in ax.get("xyz").split()]) if ax is not None else np.array([0, 0, 1.0])
        jframes[j.get("name")] = (Rj @ a, pj, j.find("child").get("link"))
        Rc = Rj @ axang(a, Q.get(j.get("name"), 0.0)) if j.get("type") == "revolute" else Rj
        T[j.find("child").get("link")] = (Rc, pj)
        stack.append(j.find("child").get("link"))

def subtree(l):
    out = [l]
    for j in child_of.get(l, []):
        out += subtree(j.find("child").get("link"))
    return out

bodies = []
for n, l in links.items():
    inl = l.find("inertial")
    if inl is None:
        continue
    m = float(inl.find("mass").get("value"))
    o = inl.find("origin")
    xyz = np.array([float(x) for x in (o.get("xyz", "0 0 0") if o is not None else "0 0 0").split()])
    r_ = [float(x) for x in (o.get("rpy", "0 0 0") if o is not None else "0 0 0").split()]
    I = inl.find("inertia")
    Ib = np.array([[float(I.get("ixx")), float(I.get("ixy")), float(I.get("ixz"))],
                   [float(I.get("ixy")), float(I.get("iyy")), float(I.get("iyz"))],
                   [float(I.get("ixz")), float(I.get("iyz")), float(I.get("izz"))]])
    R, p = T[n]
    Ri = R @ rpy(*r_)
    bodies.append((n, m, p + R @ xyz, Ri @ Ib @ Ri.T))
R7, p7 = T["iiwa14_link_7"]
head = p7 + R7 @ np.array([0, 0, TOOL_OFF])
bodies.append(("tool", TOOL_MASS, head, np.zeros((3, 3))))
print(f"total mass {sum(b[1] for b in bodies):.1f} kg, hand+mount+tool beyond link 7: "
      f"{sum(b[1] for b in bodies if b[0] in subtree('iiwa14_link_7') + ['tool']) - [b for b in bodies if b[0]=='iiwa14_link_7'][0][1]:.2f} kg; head at {np.round(head, 3)}")
for i in range(1, 8):
    a, pj, child = jframes[f"iiwa14_joint_{i}"]
    sub = set(subtree(child)) | {"tool"}
    Mii = sum(a @ Ib @ a + m * np.linalg.norm(np.cross(a, c - pj)) ** 2 for n, m, c, Ib in bodies if n in sub)
    lever = np.linalg.norm(np.cross(a, head - pj))
    print(f"joint {i}: I_eff {Mii:6.3f} kg m^2, head lever {lever:5.3f} m")
