var e={file:`fundspaces.tex`,importedAt:`2026-12-24`,checksum:`ad4b95797c28a7e7`},t=[{id:`t1`,number:`1.fundspaces.T1`,prompt:`Find a basis for the row space and column space of each matrix:
\\[
\\text{(a) } A = \\begin{bmatrix} 1 & -1 & 2 \\\\ 3 & 1 & 4 \\\\ 5 & -1 & 8 \\end{bmatrix}, \\qquad
\\text{(b) } B = \\begin{bmatrix} 1 & 1 & 1 \\\\ 2 & 2 & 2 \\\\ 3 & 4 & 5 \\end{bmatrix}, \\qquad
\\text{(c) } C = \\begin{bmatrix} 1 & 0 & 2 \\\\ 0 & 1 & -1 \\\\ 2 & 1 & 4 \\end{bmatrix}.
\\]`,parts:null,hint:null,answer:`(a) Row: $\\{(1,-1,2), (0,2,-1)\\}$, Col: $\\{(1,3,5)^{T}, (-1,1,-1)^{T}\\}$; (b) Row: $\\{(1,1,1), (0,1,2)\\}$, Col: $\\{(1,2,3)^{T}, (1,2,4)^{T}\\}$; (c) Row: standard basis of $\\mathbb{R}^{1\\times 3}$, Col: columns of $C$ ($\\operatorname{rank} = 3$).`,solution:null},{id:`t2`,number:`1.fundspaces.T2`,prompt:`Find bases for the row space, column space, and null space of each matrix, and verify the Rank–Nullity theorem:
\\[
\\text{(a) } A = \\begin{bmatrix} 1 & -1 & 2 & 0 \\\\ 0 & 1 & -1 & 2 \\\\ 1 & 0 & 1 & 2 \\end{bmatrix}, \\qquad
\\text{(b) } B = \\begin{bmatrix} 1 & 2 & -1 & 3 \\\\ 2 & 4 & 1 & 0 \\\\ 3 & 6 & 0 & 3 \\end{bmatrix},
\\]
\\[
\\text{(c) } C = \\begin{bmatrix} 2 & -1 & 3 \\\\ -1 & 2 & 0 \\\\ 0 & 1 & 1 \\end{bmatrix}, \\qquad
\\text{(d) } D = \\begin{bmatrix} 1 & 0 & -1 \\\\ 0 & 2 & 1 \\\\ 1 & 1 & 1 \\end{bmatrix}.
\\]`,parts:null,hint:null,answer:`(a) Row: $\\{(1,0,1,2), (0,1,-1,2)\\}$, Col: $\\{(1,0,1)^{T}, (-1,1,0)^{T}\\}$, Null: $\\{(-1,1,1,0)^{T}, (-2,-2,0,1)^{T}\\}$, $2+2=4$; \\
(b) Row: $\\{(1,2,0,1), (0,0,1,-2)\\}$, Col: $\\{(1,2,3)^{T}, (-1,1,0)^{T}\\}$, Null: $\\{(-2,1,0,0)^{T}, (-1,0,2,1)^{T}\\}$, $2+2=4$; \\
(c) Row: $\\{(1,0,2), (0,1,1)\\}$, Col: $\\{(2,-1,0)^{T}, (-1,2,1)^{T}\\}$, Null: $\\{(-2,-1,1)^{T}\\}$, $2+1=3$; \\
(d) Row: standard basis of $\\mathbb{R}^{1\\times 3}$, Col: columns of $D$, Null: $\\emptyset$ (trivial subspace $\\{0\\}$), $3+0=3$.`,solution:null},{id:`t3`,number:`1.fundspaces.T3`,prompt:`Analyze each of the following:`,parts:[{label:`(a)`,prompt:`From $A = \\begin{bmatrix} 1 & 2 & 3 \\\\ 2 & 4 & 6 \\end{bmatrix} \\sim R = \\begin{bmatrix} 1 & 2 & 3 \\\\ 0 & 0 & 0 \\end{bmatrix}$, a student writes $\\{(1, 0)^{T}\\}$ as a basis for $\\operatorname{Col}(A)$. Identify the error and correct it.`},{label:`(b)`,prompt:`For an invertible $2 \\times 2$ matrix $M$, a student claims $\\{(0, 0)^{T}\\}$ is a basis for $N(M)$ and $\\operatorname{nullity}(M) = 1$. Identify what is wrong.`},{label:`(c)`,prompt:`A $5 \\times 5$ matrix $P$ has $\\operatorname{nullity}(P) = 0$. Deduce $\\operatorname{rank}(P)$ and describe the solution set of $Px = b$ for any $b \\in \\mathbb{R}^{5}$.`}],hint:null,answer:`(a) Take pivot columns from $A$, not $R$: $\\{(1, 2)^{T}\\}$. (b) $0$ cannot be in a basis; basis is $\\emptyset$, $\\operatorname{nullity}(M) = 0$. (c) $\\operatorname{rank}(P) = 5$; unique solution for every $b$.`,solution:null},{id:`t4`,number:`1.fundspaces.T4`,prompt:`For a $4$-node, $5$-branch interconnect, branch voltage drops relate to node potentials $e = (e_{1}, e_{2}, e_{3}, e_{4})^{T}$ by $v_{b} = Me$, where
\\[
M = \\begin{bmatrix}
-1 & 1 & 0 & 0 \\\\
0 & -1 & 1 & 0 \\\\
0 & 0 & -1 & 1 \\\\
-1 & 0 & 0 & 1 \\\\
-1 & 0 & 1 & 0
\\end{bmatrix}.
\\]`,parts:[{label:`(a)`,prompt:`Find a basis for $N(M)$ and relate $\\dim N(M) = 1$ to grounding a reference node.`},{label:`(b)`,prompt:`Find a basis for $\\operatorname{Col}(M)$ and verify Rank–Nullity. What fails physically if $v_{b} \\notin \\operatorname{Col}(M)$?`}],hint:null,answer:`(a) $\\{(1,1,1,1)^{T}\\}$ (uniform potential shift leaves drops unchanged). (b) First three columns of $M$; $3 + 1 = 4$; $v_{b} \\notin \\operatorname{Col}(M)$ violates KVL.`,solution:null}];export{e as SOURCE,t as TUTORIAL,t as default};