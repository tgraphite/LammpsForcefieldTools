# 模块现状

**项目**：LammpsForcefieldTools
**发行包**：`lammps-forcefield-tools`
**版本**：`1.3.0`
**状态日期**：2026-12-14
**命令行入口**：`lft`

本文是开发侧的唯一模块状态来源，记录每个模块的职责、成熟度和已知边界。用户安装、参数与用法见 [使用手册](MANUAL.md)；版本变更见 [更新日志](CHANGELOG.md)。

---

## 1. 总体状态

| 维度 | 状态 | 说明 |
|---|---|---|
| 结构读入 | 稳定 | MOL2/PDB/PQR/GRO/XYZ/CIF/mmCIF/结构 JSON |
| 连接性与拓扑 | 稳定 | 显式键归一化、距离建键、角/二面角/improper/1-4 pair、镜像提升 |
| GAFF 原子类型 | 稳定 | 纯 Python 移植 `atomtype.c`，无外部二进制 |
| 电荷 | 稳定 | 输入、MMFF94、AM1-BCC、RESP/RESP2、MK、CM5/raw-CM5、ADCH；`dft-*` 先 DFT 优化几何 |
| 量化后端 | 稳定 | 纯 pySCF；单点、PCM、Hessian、ESP；geometric 几何优化 |
| 几何预优化 | 稳定 | UFF（默认）、MMFF94、DFT；短程 SD + CG |
| 键合参数 | 稳定 | 内置 GAFF 1.81 库（键/角/多项二面角/improper/LJ）；缺参策略显式 |
| 非键参数 | 稳定 | GAFF/UFF LJ 表 + 离子参数；UFF 局部规则估参 |
| LAMMPS 输出 | 稳定 | 默认 moltemplate `.lt`/`system.lt`；`--lammpsdata` 写 `.data` + `.in`（周期 PPPM） |
| GROMACS 输出 | 稳定 | `.itp/.top/.gro/.mdp` |
| 周期体系 | 稳定（有限制） | 镜像感知 IR、winding 披露；必须显式电荷 |
| 审计与诊断 | 稳定 | 内存审计 + 按需 `<name>.lft/` 纯文本披露 |
| 更新检查 | 稳定 | 缓存 + 后台线程 + 多源；只提示，不自动安装 |

---

## 2. 模块清单

状态含义：

- **稳定**：生产路径使用，有回归测试。
- **部分**：可用但覆盖范围未完整，输出会带警告。
- **兼容层**：保留旧导入路径，转发到规范实现。
- **适配/对照**：外部工具或验证专用，不进入默认生产路径。

### 2.1 顶层模块

| 模块 | 职责 | 状态 |
|---|---|---|
| `src/lft/__init__.py` | 版本与包元信息 | 稳定 |
| `src/lft/__main__.py` | `python -m lft` 入口 | 稳定 |
| `src/lft/cli.py` | 参数解析、配置合并、警告汇总 | 稳定 |
| `src/lft/config.py` | `PipelineConfig` 校验与默认值 | 稳定 |
| `src/lft/pipeline.py` | 端到端任务图、产物与披露写出 | 稳定 |
| `src/lft/audit.py` | run id、哈希、产物清单、警告 | 稳定 |
| `src/lft/optimize.py` | UFF/MMFF94/DFT 几何预优化 | 稳定 |
| `src/lft/report.py` | 人类可读运行摘要 | 稳定 |
| `src/lft/settings.py` | `lft.config` 读取与环境变量提升 | 稳定 |
| `src/lft/update.py` | 版本缓存、多源检查与更新提示 | 稳定 |
| `src/lft/errors.py` | 结构化错误类型 | 稳定 |
| `src/lft/bonds.py` | 连接性/键合项兼容导入 | 兼容层 |
| `src/lft/hessian.py` | Hessian 加载/投影兼容导入 | 兼容层 |
| `src/lft/model.py` | 结构模型兼容导入 | 兼容层 |
| `src/lft/parameters.py` | 参数记录兼容导入 | 兼容层 |
| `src/lft/units.py` | 单位换算兼容导入 | 兼容层 |

### 2.2 `domain/`

| 模块 | 职责 | 状态 |
|---|---|---|
| `src/lft/domain/structure.py` | 规范结构、原子、晶胞 | 稳定 |
| `src/lft/domain/topology.py` | 键/角/二面角/improper/pair 记录 | 稳定 |
| `src/lft/domain/parameters.py` | 后端无关参数记录 | 稳定 |
| `src/lft/domain/image.py` | 最小镜像位移与提升 | 稳定 |
| `src/lft/domain/units.py` | 规范单位换算 | 稳定 |

### 2.3 `io/`

| 模块 | 职责 | 状态 |
|---|---|---|
| `src/lft/io/loaders.py` | MOL2/PDB/PQR/GRO/XYZ/CIF/JSON 读入 | 稳定 |
| `src/lft/io/serializers.py` | 确定性 JSON 读写 | 稳定 |
| `src/lft/io/writers.py` | writer 兼容选择层 | 兼容层 |
| `src/lft/io/qc_loaders.py` | QC 产物读取兼容层 | 兼容层 |

### 2.4 `topology/`

| 模块 | 职责 | 状态 |
|---|---|---|
| `src/lft/topology/infer_bonds.py` | 距离建键、镜像位移归一化 | 稳定 |
| `src/lft/topology/enumerate_terms.py` | 角、二面角、improper、1-4 pair 枚举 | 稳定 |
| `src/lft/topology/pbc.py` | 周期图 winding 不变量 | 稳定 |

### 2.5 `forcefields/`

| 模块 | 职责 | 状态 |
|---|---|---|
| `src/lft/forcefields/gaff_typer.py` | 纯 Python GAFF 类型规则引擎 | 稳定 |
| `src/lft/forcefields/matching.py` | GAFF/UFF/manual 分派与非键参数 | 稳定 |
| `src/lft/forcefields/manual.py` | 手动参数文件解析 | 稳定 |
| `src/lft/forcefields/tables.py` | 元素、质量、LJ 表 | 部分 |
| `src/lft/forcefields/library.py` | 内置 GAFF 参数库（索引匹配、多项二面角） | 稳定 |
| `src/lft/forcefields/reference.py` | 参数库兼容层 | 兼容层 |
| `src/lft/forcefields/atomtype.py` | 外部 `atomtype` 适配 | 适配/对照 |
| `src/lft/forcefields/gaff.py` | GAFF typing 兼容导入 | 兼容层 |
| `src/lft/forcefields/uff.py` | UFF typing 兼容导入 | 兼容层 |

### 2.6 `charges/`

| 模块 | 职责 | 状态 |
|---|---|---|
| `src/lft/charges/dispatcher.py` | 电荷方法分派与守恒校验 | 稳定 |
| `src/lft/charges/input.py` | 电荷文件/结构电荷读入 | 稳定 |
| `src/lft/charges/empirical.py` | MMFF94 与 AM1-BCC 适配 | 稳定 |
| `src/lft/charges/resp.py` | RESP/RESP2 拟合 | 稳定 |
| `src/lft/charges/esp.py` | ESP 网格与约束拟合 | 稳定 |
| `src/lft/charges/density_charges.py` | Mulliken/Hirshfeld/CM5/ADCH | 稳定 |
| `src/lft/charges/_grid.py` | 确定性格点 | 稳定 |
| `src/lft/charges/_atomic_density.py` | 自由原子径向密度 | 稳定 |
| `src/lft/charges/_cm5_data.py` | CM5/ADCH 参考数据 | 稳定 |
| `src/lft/charges/semiempirical/am1.py` | 纯 Python AM1 RHF SCF | 稳定 |
| `src/lft/charges/semiempirical/bcc.py` | AM1-BCC 电荷生成 | 稳定 |
| `src/lft/charges/semiempirical/bondtype.py` | AmberTools bondtype 复现 | 稳定 |
| `src/lft/charges/acpype.py` | 外部 acpype 适配 | 适配/对照 |

### 2.7 `qc/`

| 模块 | 职责 | 状态 |
|---|---|---|
| `src/lft/qc/backend.py` | QC 协议与分派 | 稳定 |
| `src/lft/qc/pyscf_backend.py` | pySCF 单点/PCM/Hessian | 稳定 |
| `src/lft/qc/wavefunction.py` | 波函数数据容器 | 稳定 |
| `src/lft/qc/hessian.py` | Hessian 文件读取与单位归一 | 稳定 |

### 2.8 `parameterize/`

| 模块 | 职责 | 状态 |
|---|---|---|
| `src/lft/parameterize/classic.py` | 经典/手动键合参数准备 | 部分 |
| `src/lft/parameterize/hessian.py` | Hessian 键常数投影 | 部分 |

### 2.9 `backends/`

| 模块 | 职责 | 状态 |
|---|---|---|
| `src/lft/backends/moltemplate.py` | LAMMPS `.data`/`.in` 与 moltemplate 输出 | 稳定 |
| `src/lft/backends/gromacs.py` | GROMACS `.itp/.top/.gro/.mdp` | 稳定 |
| `src/lft/backends/function_map.py` | 跨引擎函数形式对照 | 稳定 |

### 2.10 `runners/`

| 模块 | 职责 | 状态 |
|---|---|---|
| `src/lft/runners/external.py` | 受控子进程执行 | 稳定 |
| `src/lft/runners/gmx.py` | `gmx grompp`/`mdrun` | 稳定 |
| `src/lft/runners/lammps.py` | `lmp` 执行 | 稳定 |
| `src/lft/runners/moltemplate.py` | moltemplate 执行 | 稳定 |
| `src/lft/runners/packmol.py` | Packmol 执行 | 稳定 |

### 2.11 `validation/`

| 模块 | 职责 | 状态 |
|---|---|---|
| `src/lft/validation/ground_truth.py` | 清单加载与计数校验 | 稳定 |
| `src/lft/validation/normalized.py` | 与文件布局无关的结构/电荷校验 | 稳定 |
| `src/lft/validation/differential.py` | 数组差分报告 | 稳定 |
| `src/lft/validation/physical.py` | 势能公式点检 | 稳定 |
| `src/lft/validation/gaff_oracle.py` | AmberTools26 oracle 隔离执行 | 对照/验证专用 |

---

## 3. 能力矩阵

| 能力 | 输入/选项 | 产物/行为 |
|---|---|---|
| 结构格式 | `.mol2`、`.pdb`、`.ent`、`.pqr`、`.gro`、`.xyz`、`.cif`、`.mmcif`、`.json` | 统一镜像感知 IR |
| 原子类型 | `gaff`、`gaff+uff`、`uff`、`manual` | GAFF 规则引擎 / UFF 回退 / 显式映射 |
| 电荷 | `input`、`mmff94`、`am1-bcc`、`cm5`、`raw_cm5`、`adch`、`mk`、`resp`、`resp2` | 原子电荷 + 守恒校验 |
| 量化 | `--qc method/basis`、`--qc-backend pyscf` | 单点、PCM、Hessian、ESP |
| 参数模式 | `classic`、`hessian` | 参考/几何/投影参数，带来源标记 |
| LAMMPS | `--output lammps` | 默认 `.lt`/`system.lt`；`--lammpsdata` 写 `.data`、`.in`；周期 PPPM |
| GROMACS | `--output gromacs` | `.itp`、`.top`、`.gro`、`.mdp` |
| 周期 | 晶体 CIF/PDB/MOL2 | 镜像提升、winding 披露、显式电荷强制 |
| 诊断 | `--debug` | `debug.txt`、`normalized_ir.json` |
| 披露 | 任何警告 | `<name>.lft/notes.txt` |
| 引擎烟测 | `--engine-smoke` | `grompp` 或 `lmp` 输入检查 |

---

## 4. 1.3.0 验证矩阵

新增 `src/lft/forcefields/uff_rules.py` 读取 UFF 表并估算键合项，`src/lft/topology/supercell.py` 处理周期路径冲突，`src/lft/backends/images.py` 流式写出镜像映射。

- `python -m pytest -q` 使用已跟踪的分子和晶体输入。缺少本机 AmberTools 时只跳过实时 oracle，对应的冻结类型仍会测试。
- `tests/test_bulk_compatibility.py` 验证金刚石、SiO₂、FeCl₂ 的跨边计数、元素、参数策略和原胞扩展。
- `scripts/gt44_runner.py` 对比五个替代体系的单帧能量。测试使用相同直接截断并对齐混合精度坐标。生产默认的长程静电不在此对照内。
- `scripts/gt44_sobtop_compare.py` 核对苯甲酸甲酯 ITP，包含多项扭转、improper 和 LJ。以上外部对照需要本地开发资产。
- `scripts/verify_handoff.sh` 运行完整工作区交接测试。跨引擎一致性无法证明力场适合指定材料的热力学或动力学研究。

## 5. 已知边界

1. **键合参数**：内置 GAFF 1.81 库覆盖键/角/二面角；极少数角（如 `h4-c-h4`）仍用几何通用值并写 `PARAMETER_GENERIC_GUESS`。多项二面角完整保留。
2. **UFF**：使用 UFF 数据和局部几何估算，谐角和弱扭转属于近似。
3. **AM1-BCC**：默认先做 UFF 预优化（`--preopt`），再做 AM1 单点；与 AmberTools `sqm` 为化学级一致（~1e-2 e）。
4. **RESP**：与 Multiwfn 参考逐原子一致到 ~2e-5–4e-5 e；MK 为单阶段无约束拟合。
5. **周期电荷**：只接受显式电荷，不做气相 ESP 拟合；winding 图必须读取 `image_map.json`。
6. **LAMMPS 输出**：固定 `real` 单位、`special_bonds lj 0 0 0.5 / coul 0 0 0.8333333333`；全周期中性且含非零部分电荷时用 `lj/cut/coul/long 10.0` + `kspace_style pppm 1.0e-4`（在 `read_data` 之后），非周期用 10 Å 直接截断。
7. **GROMACS 输出**：非周期输入补兼容盒；部分 PBC 掩码写成全周期盒并披露。
8. **外部引擎**：`--engine-smoke`、moltemplate、Packmol 需要用户环境提供可执行文件；缺失时报结构化错误。
9. **参考数据**：`references/`、`thirdparty/`、`research/`、`_scratch/`、`_archive/` 仅保留在开发工作区，不进入 GitHub 主树或发行包。
10. **范围**：不做构象搜索、体系组装、MD 采样、力场重优化或 GUI。

---

## 6. 兼容入口

以下旧导入路径保留，内部转发到规范模块：

- `lft.bonds` → `lft.topology`
- `lft.hessian` → `lft.qc.hessian` / `lft.parameterize.hessian`
- `lft.model` → `lft.domain`
- `lft.parameters` → `lft.domain.parameters`
- `lft.units` → `lft.domain.units`
- `lft.io.writers` → `lft.backends`
- `lft.io.qc_loaders` → `lft.qc`
- `lft.forcefields.gaff` / `lft.forcefields.uff` → `lft.forcefields.matching`

已移除的 CLI 入口：`--charge-file`（改用 `--charge <file>`）、`--assemble`、`--mode`。

---

## 7. 维护重点

| 优先级 | 事项 |
|---|---|
| 高 | 增加配位场景和独立的 UFF 曲线对照 |
| 高 | 为周期/晶体体系建立 1:1 数值参考后再纳入测试 |
| 中 | 固定 lint/类型检查版本与规则集 |
| 中 | 增加非周期大分子与金属配合物样例 |
| 低 | 发布流程自动化（GitHub Actions → PyPI trusted publishing） |

## 1.3 教学案例验证

2026-12-14 在本机教学案例目录验证以下输入。零电荷文件用于检查拓扑和引擎输入，原教学模型的电荷和力场需另行提供。

| 输入 | 测试 | 结果与边界 |
|---|---|---|
| 11_pure_water/build/WAT.pdb | 自动分型、电荷、LAMMPS run 0 | 3 原子、2 键通过。使用 GAFF，未复现教学水模型 |
| 21_ethanol_water/build/ETH.pdb | 自动分型、电荷、LAMMPS run 0 | 9 原子、8 键通过，未构建混合液 |
| 31_linear_polymer/simple/PLY.pdb | 零电荷、UFF、LAMMPS run 0 | 1302 原子，474 个近线性扭转省略 |
| 32_molecular_crystal/build/COF.pdb | 零电荷、UFF、LAMMPS 和 GROMACS 单帧 | 744 原子沿 z 扩为 1488，1608 键几何核对最大差 5e-14 Å。LAMMPS 提示图像标记和跨半盒范围，截断自动缩至 4.26888 Å |
| 33_crosspolymer/build_by_template/step1_build/system.pdb | 静态输入检查 | PDB 无 CONECT，无法保留 VRBPP 的跨片段反应图。需要从原始 LT/data 导入连接后才能做有效验证 |

这些结果不验证平衡性质、生产轨迹或估计参数的材料适用性。
