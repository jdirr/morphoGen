# Printing by additive manufacturing

The architected materials of morphoGen (strut and plate lattices, TPMS, foams, aperiodic
tilings...) are made by additive manufacturing, and each process has limits: the thinnest
wall and strut it builds, the narrowest hole that stays open, the opening through which
the powder or the resin of a closed cavity is removed, the overhangs it builds without
supports. `morphogen.printing` checks a part against the limits of a process, makes it
printable, and writes it for the machine: its closed surface as STL or 3MF, the struts of
a lattice as a 3MF beam lattice, its layers as a 3MF slice stack, its toolpaths (contours
and hatches of a laser, perimeters and infill of a nozzle) with the toolpath extension of
3MF, as G-code or, for a laser, as commands point by point. It also draws parts and
channels as they are built. The checks and the fixes live in
`morphogen.analysis.printability`, which also measures a part against thresholds of one's
own without a process ([measures](measures.md)); the files in `morphogen.io.printing`,
which also writes the bodies of several phases as 3MF (a material per body) and STEP
([interoperability](interop.md)); the parts ready to print, infills in shapes with shells,
skins and supports, are the model `part` ([models](models.md)).

## The processes and their limits

The processes of morphoGen carry the categories of ISO/ASTM 52900 and typical limits, each
value with the references it comes from ([theory notes](theory.md) §203):

| Process | Category | Layer | Wall | Strut | Hole | Escape hole | Gap | Self-supporting angle | Supports | A closed cavity keeps |
|---|---|---|---|---|---|---|---|---|---|---|
| `pbf_lb_m` (`lpbf`, `l-pbf`, `slm`, `dmls`, `lbm`): laser powder bed fusion of metals | PBF-LB/M | 0.03 | 0.4 | 0.4 | 1 | 5 | 0.3 | 45° (30° struts) | below the angle | loose powder |
| `pbf_eb_m` (`ebm`, `eb-pbf`, `pbf-eb`): electron beam powder bed fusion of metals | PBF-EB/M | 0.05 | 0.6 | 0.7 | - | - | - | 20° | below the angle | partially sintered powder |
| `pbf_lb_p` (`sls`, `laser_sintering`, `lb-pbf-p`): laser powder bed fusion of polymers (laser sintering) | PBF-LB/P | 0.1 | 0.8 | 0.8 | 1.5 | 3.5 | 0.5 | - | none, the powder bed | loose powder |
| `vpp` (`sla`, `dlp`, `lcd`, `msla`, `stereolithography`): vat photopolymerization (stereolithography, DLP, LCD) | VPP | 0.05 | 0.5 | 0.5 | 0.5 | 3.5 | 0.5 | 19° | below the angle | liquid resin |
| `vpp_2pp` (`2pp`, `tpp`, `dlw`, `two_photon`): two-photon polymerization (direct laser writing) | VPP | 0.5 µm | 0.4 µm | 0.4 µm | - | - | - | - | none, the uncured resin | liquid resin |
| `mex` (`fff`, `fdm`, `extrusion`): material extrusion (fused filament fabrication) | MEX | 0.2 | 0.8 | 1.4 | 2 | - | 0.5 | 45° | below the angle | air |
| `mjt` (`polyjet`, `material_jetting`): material jetting (PolyJet) | MJT | 0.03 | 1 | 1.13 | 0.5 | 4 | 0.2 | - | under every overhang | support material |
| `bjt` (`binder_jetting`, `mbj`): binder jetting of metals | BJT | 0.1 | 1 | 0.75 | 1.5 | 5 | 0.2 | - | none, the powder bed | loose powder |
| `ded_lb_m_powder` (`ded`, `ded_powder`, `lmd`, `dmd`): laser directed energy deposition of metal powder | DED-LB/M | 0.4 | 1 | - | - | - | - | 72° | below the angle | air |
| `ded_lb_m_wire` (`ded_wire`, `wire_laser`): laser directed energy deposition of metal wire | DED-LB/M | 1 | 2 | - | 4 | - | 2 | 70° | below the angle | air |
| `ded_arc_m_wire` (`waam`, `ded_arc`, `wire_arc`): arc directed energy deposition of metal wire (wire-arc additive manufacturing) | DED-Arc/M | 1.5 | 5 | - | - | - | - | 45° | below the angle | air |

Lengths in millimetres (µm where marked), angles from the plate; a dash: the process has
no such limit, or no source gives one. What each value stands for, its conditions and its
range:

* `pbf_lb_m`: Ti-6Al-4V, 316L, AlSi10Mg and IN718. Layers of 30 µm (20 to 60 µm). Walls of 0.4 mm (0.5 mm standing free, 0.1 mm single tracks with tuned parameters), struts of 0.4 mm (0.3 mm built at 20° or more). Holes of 1.0 mm with a horizontal axis, 0.7 mm with a vertical one. Downward surfaces at 45° (40° to 50°, 55° for 316L at one bureau), struts at 30°. Slenderness 37.5: bars of 0.8 mm stand up to 30 mm. Sources: ISOASTM52900, ISOASTM52911_1, Mertens2014, Thomas2009, Herzog2022, Wu2020, Echeta2020, Calignano2014, Renishaw2017, Protolabs2021, ProtolabsPoster, EOSM290.
* `pbf_eb_m`: Ti-6Al-4V on Arcam machines. Layers of 50 µm (30 to 100 µm). The thinnest section 0.6 mm in the scan plane, about 0.075 mm along the build direction; struts of 0.7 mm (0.6 mm built with a large scatter; struts of 1 mm behave as 0.58 to 0.70 mm). Struts at 20° from the plate, plates of 1 mm at 15°; large downward surfaces still need supports to carry the heat. The sintered powder is blasted out of blind holes to about twice their diameter: no hole, escape hole, bridge or gap was found. Sources: ISOASTM52900, ISOASTM52911_3, Lhuissier2016, Suard2015, Vayre2014, Echeta2020, Cansizoglu2008, IFAMQ20.
* `pbf_lb_p`: Polyamide 12. Layers of 0.1 mm (0.1 to 0.12 mm). Walls and pins of 0.8 mm; lattice struts of 0.5 mm built, their load-bearing thickness about 0.21 mm less than designed. Holes of 1.5 mm (1.0 to 2.0 mm), two escape holes of 3.5 mm per closed cavity, and gaps of at least 8 mm in lattices for the loose powder to clear. Shrinks by 3 to 3.5 %. Sources: ISOASTM52900, ISOASTM52911_2, Neff2015, Seepersad2012, HubsSLS, FormlabsFuseDG, ProtolabsPoster, MaterialisePA12SLS, Jiang2018.
* `vpp`: Layers of 50 µm (25 to 100 µm). Walls of 0.5 mm against a support, 1.0 mm standing free; wires of 0.2 mm stand 7 mm, of 1.5 mm 30 mm. Overhangs at 19° only when they reach less than 1 mm. Laser spot of 85 µm (SLA), pixels of 50 µm (LCD) or 27 µm (DLP). Without drain holes, a closed cavity keeps resin or air and may burst while built. Sources: ISOASTM52900, FormlabsF4DS, FormlabsF3DS, FormlabsF3vsF2, FormlabsResinTS, HubsSLA, ProtolabsPoster, UZHDLP, Gong2015.
* `vpp_2pp`: IP-Dip with a 63x objective (NA 1.4): lines of 0.4 µm (0.65 µm for IP-S with 25x), voxels about 2.5 times longer along the beam. Slenderness 53: beams of 3 µm fixed at both ends collapse beyond about 160 µm when dried. Development removes the resin, which must reach every cavity; IP-Dip shrinks by 5 to 10 %. Sources: ISOASTM52900, Liu2018, Gissibl2016, Bauer2016, FischerWegener2013.
* `mex`: A nozzle of 0.4 mm and lines of 0.45 mm. Layers of 0.2 mm (0.1 to 0.32 mm: at most 80 % of the nozzle). Struts of 1.4 mm on a Bowden extruder; 0.7 mm struts built by a direct drive came out 0.89 mm. Overhangs at 45° (40° to 50°, with the temperature, the fan and the speed), bridges of 10 mm (5 to 45 mm). A closed cavity keeps air. Sources: ISOASTM52900, ProtolabsFDM, ProtolabsPoster, GuerraSilva2021, PrusaModeling, PrusaNozzles, CuraDef, Jiang2019, FernandezVicente2015, HubsFDM.
* `mjt`: Layers of 16 to 30 µm, 42 µm in the plane. Every overhang is jetted on support, removed by a water jet: rigid beams of 1.13 mm survive it, flexible ones of 3.0 mm. Without support material, faces stand from 85° (80° along the roller). Holes of 2 to 4 mm let the support out of cavities deeper than 50 mm. Sources: ISOASTM52900, Meisel2015, MeiselWilliams2015, StratasysDfAM, ProtolabsPoster, XometryPolyJet.
* `bjt`: Stainless steels. Layers of 0.1 mm (35 to 140 µm). Walls of 1.0 mm for parts up to 76 mm (1.5 to 3.2 mm for larger parts), bosses of 0.75 mm; machines with fine powders build 0.1 to 0.2 mm. The powder carries the part while it is printed; in sintering, overhangs longer than their thickness sag, and the part shrinks by 15 to 20 % (scale it before the check). Sources: ISOASTM52900, Mostafaei2021, BlunkSeibel2024, ProtolabsPoster, HubsBJ, HPMetalJet.
* `ded_lb_m_powder`: 316L, a spot of 3 mm and a bead of 2.93 mm; layers of 0.4 mm (0.2 to 0.5 mm). Walls of one bead; features of 0.38 to 1 mm with fine spots. Single beads lean to 72° from the plate with a three-axis head, walls of several beads to 77° to 81°; a tilting head lifts the limit. Lines 2.2 mm apart: beads overlapped by 25 %. Accuracy 0.5 to 1.0 mm. Sources: ISOASTM52926_4, Ahn2021, Belchou2022, DebRoy2018.
* `ded_lb_m_wire`: Beads of 1 to 2 mm, layers of 0.6 to 1.2 mm. Holes of 4 mm along the build direction; across it, a teardrop or machining. No bridge: spans are built on supports of wire, machined off. Allow about 1.5 mm for machining. Sources: ISOASTM52926_4, Ahn2021, Meltio.
* `ded_arc_m_wire`: Low-alloy steels, a wire of 1.2 mm and one bead per layer. Layers of 0.8 to 1.7 mm (1 to 2 mm is usual). Walls of 5 to 5.6 mm when each layer cools for 60 s or more before the next, 6 to 10 mm without a dwell, then thicker at the top than at the foot; 4 mm built with a wire of 0.8 mm, 2.5 mm in mild steel by cold metal transfer. Overhangs at 45° with the torch kept vertical. A torch turned along the wall built walls at 15° without supports, and horizontal ones that reach out 80 to 100 mm, smoothest at a travel speed near 0.2 m/min; faster, a heavy bead drips. The flat plate inside a horizontal wall of steel is a third thinner than inside a vertical one. The faces are wavy (0.3 to 0.6 mm, root mean square): the flat plate inside walls of 185 x 45 mm keeps 54 to 68 % of their thickness, so allow 1 to 1.5 mm per face for machining. Sources: ISOASTM52900, Pereira2022, Kazanas2012, Williams2016, WAAMRepository2025.

The references, by their keys (the vendor documents read on 1 December 2026):

* Ahn2021: D.-G. Ahn, Directed Energy Deposition (DED) Process: State of the Art, Int. J. Precis. Eng. Manuf.-Green Technol. 8(2) (2021) 703-742. doi:10.1007/s40684-020-00302-7
* Bauer2016: J. Bauer, A. Schroer, R. Schwaiger, O. Kraft, Approaching theoretical strength in glassy carbon nanolattices, Nat. Mater. 15(4) (2016) 438-443. doi:10.1038/nmat4561
* Belchou2022: A.P. Belchou, A. Jacob, S. Joshi, E.W. Reutzel, P. Coutts, Studies on thin and thick-walled SS316L overhanging specimens manufactured using powder-fed laser-based directed energy deposition, Proc. 33rd Annual Int. Solid Freeform Fabrication Symposium, Austin, 2022, pp. 1811-1825.
* BlunkSeibel2024: H. Blunk, A. Seibel, Design guidelines for metal binder jetting, Prog. Addit. Manuf. 9(4) (2024) 725-732. doi:10.1007/s40964-023-00475-y
* Calignano2014: F. Calignano, Design optimization of supports for overhanging structures in aluminum and titanium alloys by selective laser melting, Mater. Des. 64 (2014) 203-213. doi:10.1016/j.matdes.2014.07.043
* Cansizoglu2008: O. Cansizoglu, O. Harrysson, D. Cormier, H. West, T. Mahale, Properties of Ti-6Al-4V non-stochastic lattice structures fabricated via electron beam melting, Mater. Sci. Eng. A 492(1-2) (2008) 468-474. doi:10.1016/j.msea.2008.04.002
* CuraDef: UltiMaker Cura, resources/definitions/fdmprinter.def.json (base settings). https://github.com/Ultimaker/Cura/blob/main/resources/definitions/fdmprinter.def.json (read on 1 December 2026)
* DebRoy2018: T. DebRoy, H.L. Wei, J.S. Zuback, T. Mukherjee, J.W. Elmer, J.O. Milewski, A.M. Beese, A. Wilson-Heid, A. De, W. Zhang, Additive manufacturing of metallic components - Process, structure and properties, Prog. Mater. Sci. 92 (2018) 112-224. doi:10.1016/j.pmatsci.2017.10.001
* Echeta2020: I. Echeta, X. Feng, B. Dutton, R. Leach, S. Piano, Review of defects in lattice structures manufactured by powder bed fusion, Int. J. Adv. Manuf. Technol. 106(5-6) (2020) 2649-2668. doi:10.1007/s00170-019-04753-4
* EOSM290: EOS, EOS M 290 system data sheet. https://www.eos.info/metal-solutions/metal-printers/data-sheets/sds-eos-m-290 (read on 1 December 2026)
* FernandezVicente2015: M. Fernandez-Vicente, M. Canyada, A. Conejero, Identifying limitations for design for manufacturing with desktop FFF 3D printers, Int. J. Rapid Manuf. 5(1) (2015) 116-128. doi:10.1504/IJRAPIDM.2015.073551
* FischerWegener2013: J. Fischer, M. Wegener, Three-dimensional optical laser lithography beyond the diffraction limit, Laser Photonics Rev. 7(1) (2013) 22-44. doi:10.1002/lpor.201100046
* FormlabsF3DS: Formlabs, Design specifications for 3D models, Form 3 and 3B (Clear Resin, 100 µm layers). https://formlabs.com/support/Design-specifications-for-3D-models-form-3 (read on 1 December 2026)
* FormlabsF3vsF2: Formlabs, Form 3 vs Form 2 (laser spots). https://formlabs.com/blog/form-3-form-2-3d-printer-comparison/ (read on 1 December 2026)
* FormlabsF4DS: Formlabs, Design specifications for 3D models, Form 4 generation (Grey Resin V5, 50 µm layers). https://formlabs.com/support/Design-specifications-for-3D-models-Form-4-generation/ (read on 1 December 2026)
* FormlabsFuseDG: Formlabs, Fuse Series SLS design guide (Nylon 12). https://formlabs.com/global/white-papers/fuse-series-sls-design-guide/ (read on 1 December 2026)
* FormlabsResinTS: Formlabs, Form 4 technical specifications. https://formlabs.com/3d-printers/resin/tech-specs/ (read on 1 December 2026)
* Gissibl2016: T. Gissibl, S. Thiele, A. Herkommer, H. Giessen, Sub-micrometre accurate free-form optics by three-dimensional printing on single-mode fibres, Nat. Commun. 7 (2016) 11763. doi:10.1038/ncomms11763
* Gong2015: H. Gong, M. Beauchamp, S. Perry, A.T. Woolley, G.P. Nordin, Optical approach to resin formulation for 3D printed microfluidics, RSC Adv. 5(129) (2015) 106621-106632. doi:10.1039/c5ra23855b
* GuerraSilva2021: R. Guerra Silva, M.J. Torres, J. Zahr Viñuela, A.G. Zamora, Manufacturing and Characterization of 3D Miniature Polymer Lattice Structures Using Fused Filament Fabrication, Polymers 13(4) (2021) 635. doi:10.3390/polym13040635
* Herzog2022: D. Herzog, K. Asami, C. Scholl, C. Ohle, C. Emmelmann, A. Sharma, N. Markovic, A. Harris, Design guidelines for laser powder bed fusion in Inconel 718, J. Laser Appl. 34(1) (2022) 012015. doi:10.2351/7.0000508
* HPMetalJet: HP, HP Metal Jet technology, technical white paper 4AA7-3333EEW, September 2022. https://press.hp.com/content/dam/sites/garage-press/press/press-kits/2022/hp-metal-jet-s100-solution/Metal%20Jet%20Tech%20White%20Paper_Final.pdf (read on 1 December 2026)
* HubsBJ: Protolabs Network (Hubs), How to design parts for binder jetting 3D printing. https://www.hubs.com/knowledge-base/how-design-parts-binder-jetting-3d-printing/ (read on 1 December 2026)
* HubsFDM: Protolabs Network (Hubs), How to design parts for FDM 3D printing. https://www.hubs.com/knowledge-base/how-design-parts-fdm-3d-printing/ (read on 1 December 2026)
* HubsSLA: Protolabs Network (Hubs), How to design parts for SLA 3D printing. https://www.hubs.com/knowledge-base/how-design-parts-sla-3d-printing/ (read on 1 December 2026)
* HubsSLS: Protolabs Network (Hubs), How to design parts for SLS 3D printing. https://www.hubs.com/knowledge-base/how-design-parts-sls-3d-printing/ (read on 1 December 2026)
* IFAMQ20: Fraunhofer IFAM, Electron beam melting system Arcam Q20plus, equipment sheet, 2020. https://www.ifam.fraunhofer.de/content/dam/ifam/de/documents/dd/Datenblaetter_Technologien_Neu/ICAM_Elektronenstrahlschmelzanlage%20Arcam%20Q20plus.pdf (read on 1 December 2026)
* ISOASTM52900: ISO/ASTM 52900:2021, Additive manufacturing - General principles - Fundamentals and vocabulary, 2nd edition, ISO, Geneva, 2021. https://www.iso.org/standard/74514.html
* ISOASTM52911_1: ISO/ASTM 52911-1:2019, Additive manufacturing - Design - Part 1: Laser-based powder bed fusion of metals, ISO, Geneva, 2019. https://www.iso.org/standard/72951.html
* ISOASTM52911_2: ISO/ASTM 52911-2:2019, Additive manufacturing - Design - Part 2: Laser-based powder bed fusion of polymers, ISO, Geneva, 2019. https://www.iso.org/standard/72952.html
* ISOASTM52911_3: ISO/ASTM 52911-3:2023, Additive manufacturing - Design - Part 3: PBF-EB of metallic materials, ISO, Geneva, 2023. https://www.iso.org/standard/81137.html
* ISOASTM52926_4: ISO/ASTM 52926-4:2023, Additive manufacturing of metals - Qualification principles - Part 4: Qualification of operators for DED-LB, ISO, Geneva, 2023. https://www.iso.org/standard/78531.html
* Jiang2018: J. Jiang, X. Xu, J. Stringer, Support Structures for Additive Manufacturing: A Review, J. Manuf. Mater. Process. 2(4) (2018) 64. doi:10.3390/jmmp2040064
* Jiang2019: J. Jiang, X. Xu, J. Stringer, Effect of Extrusion Temperature on Printable Threshold Overhang in Additive Manufacturing, Procedia CIRP 81 (2019) 1376-1381. doi:10.1016/j.procir.2019.04.047
* Kazanas2012: P. Kazanas, P. Deherkar, P. Almeida, H. Lockett, S. Williams, Fabrication of geometrical features using wire and arc additive manufacture, Proc. Inst. Mech. Eng. B J. Eng. Manuf. 226(6) (2012) 1042-1051. doi:10.1177/0954405412437126
* Lhuissier2016: P. Lhuissier, C. de Formanoir, G. Martin, R. Dendievel, S. Godet, Geometrical control of lattice structures produced by EBM through chemical etching: Investigations at the scale of individual struts, Mater. Des. 110 (2016) 485-493. doi:10.1016/j.matdes.2016.08.029
* Liu2018: Y. Liu, J.H. Campbell, O. Stein, L. Jiang, J. Hund, Y. Lu, Deformation Behavior of Foam Laser Targets Fabricated by Two-Photon Polymerization, Nanomaterials 8(7) (2018) 498. doi:10.3390/nano8070498
* MaterialisePA12SLS: Materialise, Design guidelines, PA 12 (SLS). https://www.materialise.com/en/academy/industrial/design-am/pa12-sls (read on 1 December 2026)
* Meisel2015: N.A. Meisel, Design for Additive Manufacturing Considerations for Self-Actuating Compliant Mechanisms Created via Multi-Material PolyJet 3D Printing, PhD dissertation, Virginia Polytechnic Institute and State University, 2015. http://hdl.handle.net/10919/54033
* MeiselWilliams2015: N. Meisel, C. Williams, An Investigation of Key Design for Additive Manufacturing Constraints in Multimaterial Three-Dimensional Printing, J. Mech. Des. 137(11) (2015) 111406. doi:10.1115/1.4030991
* Meltio: Meltio, Design Guidelines, version 4.3, 2025. https://meltio3d.com/wp-content/uploads/2026/01/Meltio_Design-Guidelines_v.4.3.pdf (read on 1 December 2026)
* Mertens2014: R. Mertens, S. Clijsters, K. Kempen, J.-P. Kruth, Optimization of Scan Strategies in Selective Laser Melting of Aluminum Parts With Downfacing Areas, J. Manuf. Sci. Eng. 136(6) (2014) 061012. doi:10.1115/1.4028620
* Mostafaei2021: A. Mostafaei, A.M. Elliott, J.E. Barnes, F. Li, W. Tan, C.L. Cramer, P. Nandwana, M. Chmielus, Binder jet 3D printing - Process parameters, materials, properties, modeling, and challenges, Prog. Mater. Sci. 119 (2021) 100707. doi:10.1016/j.pmatsci.2020.100707
* Neff2015: C. Neff, N. Hopkinson, N.B. Crane, Selective Laser Sintering of Diamond Lattice Structures: Experimental Results and FEA Model Comparison, Proc. 26th Annual Int. Solid Freeform Fabrication Symposium, Austin, 2015, pp. 1104-1117.
* Protolabs2021: Protolabs, Designing for metal 3D printing (DMLS design guide). https://www.protolabs.com/media/bn1dvyuy/pl_3dp_dmls_design_guide_en.pdf (read on 1 December 2026)
* ProtolabsFDM: Protolabs, Fused deposition modeling. https://www.protolabs.com/services/3d-printing/fused-deposition-modeling/ (read on 1 December 2026)
* ProtolabsPoster: Protolabs, Design rules for 3D printing (poster, 2023). https://www.protolabs.com/media/viknghfd/pl_3dp_design_rules_en.pdf (read on 1 December 2026)
* PrusaModeling: Prusa Research, Modeling with 3D printing in mind. https://help.prusa3d.com/article/modeling-with-3d-printing-in-mind_164135 (read on 1 December 2026)
* PrusaNozzles: Prusa Research, Creating profiles for different nozzles. https://help.prusa3d.com/article/creating-profiles-for-different-nozzles_127540 (read on 1 December 2026)
* Pereira2022: A. Pereira, D. Carou, M. Fenollera, T. Prado, B. Gapiński, M. Wieczorowski, Experimental study on the manufacturing of steel inclined walls by directed energy deposition based on dimensional and 3D surface roughness measurements, Materials 15(14) (2022) 4994. doi:10.3390/ma15144994
* Renishaw2017: M. Saunders, Design for metal AM: a beginner's guide, Renishaw, 2017. https://www.renishaw.com/resourcecentre/en/details/feature-article-design-for-metal-am-a-beginners-guide--111752 (read on 1 December 2026)
* Seepersad2012: C.C. Seepersad, T. Govett, K. Kim, M. Lundin, D. Pinero, A designer's guide for dimensioning and tolerancing SLS parts, Proc. 23rd Annual Int. Solid Freeform Fabrication Symposium, Austin, 2012, pp. 921-931.
* StratasysDfAM: Stratasys, Design guide for PolyJet additive manufacturing (DOC-01103, July 2020). https://support.stratasys.com/SupportCenter/HTML5UserGuides/Design_DFAM_Guide_July_2020/Responsive%20HTML5/DOC-01103_x_Design-PJ-AM-Guide-HTML/DfAM_Guide-Chapter/DfAM_Guide-Chapter.htm (read on 1 December 2026)
* Suard2015: M. Suard, Caractérisation et optimisation de structures treillis fabriquées par EBM, PhD thesis, Université Grenoble Alpes, 2015. https://theses.hal.science/tel-01241583
* Thomas2009: D. Thomas, The development of design rules for selective laser melting, PhD thesis, University of Wales Institute, Cardiff, 2009. doi:10.25401/cardiffmet.20974597
* UZHDLP: University of Zurich, Additive Manufacturing Facility, Design guideline DLP, 18 December 2019. https://www.amf.uzh.ch/dam/jcr:87dd30e8-3207-475d-b967-c4ba4aa677e1/Design-Guideline-DLP.pdf (read on 1 December 2026)
* Vayre2014: B. Vayre, Conception pour la fabrication additive, application à la technologie EBM, PhD thesis, Université de Grenoble, 2014. https://theses.hal.science/tel-01304269
* WAAMRepository2025: AIMEN, Fraunhofer SCAI, EBAMS, Wire-arc Additive Manufacturing Open Repository, Zenodo, 2025. doi:10.5281/zenodo.17608626 (the scans of its walls measured by morphoGen)
* Williams2016: S.W. Williams, F. Martina, A.C. Addison, J. Ding, G. Pardal, P. Colegrove, Wire + Arc Additive Manufacturing, Mater. Sci. Technol. 32(7) (2016) 641-647. doi:10.1179/1743284715Y.0000000073
* Wu2020: Z. Wu, S.P. Narra, A. Rollett, Exploring the fabrication limits of thin-wall structures in a laser powder bed fusion process, Int. J. Adv. Manuf. Technol. 110(1-2) (2020) 191-207. doi:10.1007/s00170-020-05827-4
* XometryPolyJet: N. Mroncz, PolyJet design tips, Xometry Pro, 8 July 2025. https://xometry.pro/en/articles/3d-printing-polyjet-design-tips/ (read on 1 December 2026)

The values are typical of a process; those of a machine, a material and a set of
parameters replace them: in Python as limits with their units, in a configuration in the
section `printability`, on the command line with `--limit`, or in a file of processes of
one's own (`morphogen.printing.load_processes`). A length written without its unit, a number
or a text (`0.3`, `3e-1`, a build volume `200 200 200`), is in the unit of the part, and in
metres in a file of processes.

```python
import morphogen as mg

print(mg.printing.list_processes())  # the names of the processes
lpbf = mg.printing.get_process("lpbf")  # an alias of pbf_lb_m
print(lpbf.lengths("mm"))  # its limits in millimetres
mine = lpbf.replace("mm", min_wall=0.3, overhang=40)  # a machine of one's own
```

## The limits against the literature

The limits above are design recommendations for usual conditions. What the peer-reviewed
literature reports on them is in `morphogen.printing.literature`: 76 results from 37 journal
articles, theses and reviewed proceedings (no guide of a maker or a service bureau;
gathered in December 2026), each a value with its kind, its material, its conditions and
its source. A result is a design rule of its authors (`recommended`), the extreme that was
built (`built`: the thinnest wall, the narrowest channel, the lowest strut...), what failed
(`failed`) or a relation (`law`); it bears on a limit of the processes, or on a topic beside
them (the longest cantilever, holes with a horizontal axis, the cells cleared of powder,
the roughness, the struts as built, the shrinkage of a green part).

`compare_literature` sets each limit of a process against the results on that process: a
limit is `within` what was built and recommended, `stricter` than all of it, or `laxer` (it
lets through what failed, or less than anything built or recommended); a layer is `within`
the layers of the literature or `differs` from them; `none` when no result bears on the
limit. The literature reports the best of tuned processes as well as rules for usual
conditions: a stricter limit is expected, a laxer one is worth a look.

```python
import morphogen as mg

for c in mg.printing.compare_literature("lpbf"):
    print(c.describe())  # "min_wall 0.4 mm: within", then each result and its source
built = mg.printing.evidence("vpp", "min_hole", kind="built")  # the narrowest channels
refs = mg.printing.literature.literature_sources()  # the references by their keys
```

| Process | Within | Stricter than the literature | Laxer | Layer |
|---|---|---|---|---|
| `pbf_lb_m` | walls 0.4 (0.4 built, 0.2 to 0.3 failed), struts 0.4 (0.2 built), escape holes 5 (bores of 2 to 3 kept their powder), overhangs 45° (25° to 45° advised, 30° built with tuned parameters) | holes 1 (channels of 0.5 built), gaps 0.3 (pin joints with a clearance of 0.09), struts at 30° (20° built) | - | 0.03 (0.025 in a study of overhangs) |
| `pbf_eb_m` | - | - | - | 0.05, within |
| `pbf_lb_p` | - | - | struts 0.8 (1 advised for an elastomer) | - |
| `vpp` | - | walls 0.5 (0.094 built), struts 0.5 (0.2 advised), holes 0.5 (channels of 0.018 to 0.154 built) | - | 0.05 (0.01 for the narrowest channels) |
| `vpp_2pp` | - | slenderness 53 (pillars of 80 built) | - | - |
| `mex` | bridges of 10 | - | struts 1.4 (2 advised) | - |
| `mjt` | - | - | - | 0.03 (0.016) |
| `bjt` | - | walls 1 (0.15 built after sintering), holes 1.5 (0.2 advised) | - | 0.1 (0.035) |
| `ded_lb_m_powder` | - | walls 1 (0.46 to 0.49 built), overhangs at 72° (45° built) | - | 0.4 (0.18 to 0.2) |
| `ded_lb_m_wire` | - | walls 2 (0.7 to 0.8 built by micro wire deposition) | - | 1 (0.3 to 0.375) |
| `ded_arc_m_wire` | walls 5 (4 to 5.6 built, 2.5 for a cone), overhangs at 45° (the limit of a vertical torch; 15° built with the torch turned along the wall) | - | - | 1.5, within (1 to 2 advised) |

Lengths in millimetres, angles from the plate. The limits of the processes are kept as
they are: most results were built with tuned parameters on one machine. A check of
`printability` that fails cites up to three results on its limits for the process, those
read with a high confidence first (the `literature` of its finding, in the report and its
JSON); a process of one's own cites none.

Two laws of that literature come as functions. The steps of the layers make a surface at
an angle $\theta$ from the plate rough, $R_a = t \cos\theta / 4$ for layers of thickness $t$
(Strano et al. 2013; vertical walls and flat faces have no steps): `stair_step_roughness`,
and `surface_roughness` over the area of a surface, all its faces or the downward or upward
ones only. In directed energy deposition, $n$ tracks of width $d$ overlapped by a share $r$
build a wall $n d - (n - 1) r d$ thick, which must be at least the thickness wanted plus
half the accuracy of the process (Ponche et al. 2012): `deposited_wall` gives the fewest
tracks and their wall.

```python
mg.printing.stair_step_roughness(45.0, 0.03)  # 0.0053 mm for layers of 30 µm at 45°
surface = mg.io.read_stl("bcc.stl")  # or mg.mesh.surface_mesh of an image
mg.printing.surface_roughness(surface, 0.03, "+z", faces="downward")
mg.printing.deposited_wall(1.0, 0.8, overlap=0.3, accuracy=0.2)  # (2, 1.36): two tracks
```

## The printability of a part

A part is the box of a realization (or a voxel image), its solid the phase 1, built along
+z from its lower face (`build`: any of the six directions of the axes). Its lengths are
in the unit of its domain (millimetres when it gives none). With a process,
`printability` gives each check, its value and the limit of the process, and a map of the
voxels at fault; the voxels are a sixth of the smallest limit of the process, and the
measures of the walls and overhangs, slow on such voxels, are taken only with
`measures=True`:

```python
lattice = mg.models.StrutLattice(cell="bcc", cell_size=2.0, strut_radius=0.25)
part = lattice.generate(mg.Domain(size=10.0, periodic=False, unit="mm"), seed=1)
report = mg.printing.printability(part, "pbf_lb_m")
print(report)  # walls, pores, closed cavities, drainage, islands, overhangs, struts
print(report.printable, report.record())  # the verdict, one value per check
report.write("bcc_printability.json")
mg.io.save_image(report.map, "bcc_faults.vti")  # 2 thin, 3 unsupported, 4 loose...
```

| Check | What fails |
|---|---|
| `walls` | the solid thinner than `min_wall` (the opening of the solid by a ball of that diameter) |
| `pores` | the voids narrower than `gap` (`min_hole` when the process gives no gap), which the process fuses |
| `trapped` | the closed cavities, full of powder or resin (escape holes of `drain` advised) |
| `drainage` | the voids cut off from the outside by channels narrower than `gap`, which fuse (an error); those reached through channels narrower than `min_hole` only, slow to clear (a warning) |
| `islands` | the solid joined to neither the plate nor the part |
| `overhangs` | the solid that the layers below do not support at the self-supporting angle (`strut_overhang` for strut lattices; bridges resting on both ends up to `bridge`) |
| `struts` | the struts of a lattice, exactly: thinner than `min_strut`, more horizontal than the angle of struts (but horizontal bridges), more slender than the process allows |
| `size` | a part larger than the build volume |

The bcc lattice above is printable by laser powder bed fusion: its struts rise at 35.3°
from the plate along any axis of the cell, above the 30° at which the struts of that
process stand (its surfaces stand at 45°); the windows between its cells, narrower than the
hole of 1 mm of the process, are slow to clear of powder (a warning). By material
extrusion, its struts are too thin (1.4 mm) and too flat (45°); by electron beam melting
or laser sintering, too thin. `build_directions` ranks the six axes as build directions of
a part. A check that fails cites what the literature reports on its limits for the
process ([above](#the-limits-against-the-literature)).

## Printable parts

`make_printable` removes faults from the voxels of a part: it thickens the walls thinner
than `min_wall` (inward where a face of the box cuts them), fills the pores narrower than
`gap` and the closed cavities, removes the unsupported solid and the loose pieces; the
image says the volume each fix changed.

```python
image = mg.printing.make_printable(part, "pbf_lb_m", fixes=["walls", "trapped", "islands"])
print(image.metadata["printable"]["volume_changes"])
```

## Parts and channels as built

Powder bed fusion does not leave the surfaces that were drawn. A roof comes down into the
powder under it, and the sides of a channel come in. `as_built_part` moves the surface of
a part by the slope of each of its points, `as_built_channel` gives the section of a
straight circular channel in closed form, and `compensated_channel` the section to draw so
that it is built round ([theory notes](theory.md) §371). The process is the `AsBuilt` of
the struts ([lattices](lattices.md)).

```python
from morphogen.printing import as_built_channel, as_built_part, compensated_channel
from morphogen.validation.overhangs import process

surface = process()  # IN625, layers of 20 µm, from scans of NIST: see the limits below
channel = as_built_channel(2.0, surface)  # drawn 4 mm in diameter, along the plate
print(channel.width, channel.height, channel.area, channel.hydraulic_diameter)  # 3.86, 3.39...
as_built_channel(2.0, surface, angle=45)  # its axis at 45° from the plate

drawn = compensated_channel(2.0, surface).drawn_contour  # to draw instead: it ends in a peak
image = as_built_part(part, surface, voxel_size=0.05)  # voxels, to measure or to homogenize
```

The displacement has three causes: the `offset` of the contours in the plane of the layers
(`in_plane`), the depth `sink` to which a pool melts below its layer, and the `dross` of the
flattest surfaces. `as_built_part` takes a structure of morphoGen, a voxel image or a closed
triangle surface; it also draws the layers and, where the process has them, the particles and
beads of the powder. Voxels too coarse for the powder are refused.

These constants were fitted on the channels, 4 mm in diameter, of four parts built and
scanned by NIST (`morphogen.validation.overhangs`), which they give to 8 to 10 µm (root
mean square). A face at 45°, left out of the fit, comes out 13 to 20 µm off, for 123 to
173 µm measured. Before you use them:

* they are those of one alloy, one machine and one diameter. Fit your own with
  `overhangs.calibrate` on a scan of a channel;
* on the outer walls of the same parts the metal lies 25 to 52 µm inside the drawing,
  where the sides of the channel have about 70 µm in excess. One `offset` does not
  describe both;
* the law sees the slope of a surface, not the width of its overhang. It does not hold for
  a wide flat roof, nor for a surface held by supports.

## Walls as deposited

A wall built bead by bead is not the plate that was drawn. `morphogen.analysis.walls` measures
one on its scan, with its substrate or not ([theory notes](theory.md) §367): the positions of
its two faces, its thickness and how it changes with the height, the thicknesses of the flat
plates as stiff in tension and in bending, the waves of its faces, and the thickest flat plate
that can be machined out of it:

```python
wall = mg.analysis.measure_wall(mg.io.read_stl("wall.stl"))  # millimetres
print(wall.summary())  # height, thickness, waviness, machined...
low, high = wall.equivalent_thickness("bending", axis="up")  # across the layers
print(wall.machined()["thickness"])  # the flat plate inside
```

Twelve walls of steel welded by an arc are measured in a
[case study](case_waam_walls.md): 4.9 to 6.9 mm thick, they hold a flat plate of 54 to 68 % of
that thickness.

### Walls drawn as built

`DepositedWall` draws more walls like one that was measured, one bead thick: their mean
thickness, the ripple of their layers and the random relief of each face.
`DepositedWall.measured` identifies them on the faces of a wall, curved or not, [straightened out of
its tomography](measures.md#cracks-found-in-the-tomography-of-a-wall). `COUPONS_316L` holds four
walls of 316L stainless steel identified on public tomographies, two settings of a laser and a
powder (§362):

```python
import numpy as np
from morphogen.printing.deposited_walls import COUPONS_316L, section_moduli

wall = COUPONS_316L[10]  # 850 W, 6 mm/s, layers of 0.69 mm
wall.thickness, wall.right.rms, wall.left.rms  # 2.68 mm; outer and inner relief, mm
image = wall.image(16.0, 14.0, 0.2, seed=0)  # voxels, periodic along and up the wall
right, left, spacing = wall.faces(16.0, 14.0, 0.2, seed=0)
even = section_moduli(left - right, 0.5 * (left + right))
even["mean"], even["tension_along"], even["bending_up"]  # the even plates as stiff, mm
```

### Walls lined with continuous fibres

Some printers lay a filament of continuous fibres along the walls of a part, in some of its layers.
`Lining` describes the strips along the two sides of a wall, `LinedWalls` lays them in the mesh of a
sheet and gives its stiffness point by point ([theory notes](theory.md) §429):

```python
from morphogen.homogenization import Material, PlaneCell
from morphogen.laminates.plies import Ply
from morphogen.mesh.triangles import section_mesh
from morphogen.printing import LinedWalls, Lining

lattice = mg.models.AuxeticLattice(
    rib_length=12.0, angle=-30.0, length_ratio=2.0, thickness=2.4, corner_radius=0.6
)
mesh = section_mesh(lattice.generate(lattice.cell_domain(1)), size=0.8, phases="solid", order=2)
nylon = Material(young=1000.0, poisson=0.35)  # MPa
filament = Ply.orthotropic(
    "glass", E1=21000, E2=2300, G12=800, nu12=0.3, thickness=0.1, density=1.6
)
lining = Lining(0.6, offset=0.4, share=0.5)  # mm: 0.4 mm of nylon first, in half of the layers
lining.wall_moduli(2.4, 21000.0, 1000.0)  # a straight wall, stretched and bent: MPa
walls = LinedWalls(mesh, lining)
lined = PlaneCell(mesh, walls.stiffness(filament, nylon)).moduli()
walls.length(), lined["E2"] / PlaneCell(mesh, nylon).moduli()["E2"]  # mm a layer; the gain
```

The strips are placed from the surface, and the offset counts as much as their number: a wall
that bends is stiffened by what lies far from its middle. `walls.kinking` says where the fibres are
pressed enough to kink.

## STL and 3MF

`mg.export` (`morphogen.io.printing.write_part`) writes the closed surface of the solid of
a realization or of an image as STL or 3MF, and checks it on the way with `printability`
(the report beside the file, the `fixes` applied before the surface is written, the part
refused when `strict`):

```python
mg.export(part, "bcc.stl")  # its surface
mg.export(part, "bcc.3mf", printability={"process": "pbf_lb_m", "fixes": ["islands"]})
mg.export(part, "bcc_beams.3mf", beams=True)  # its struts as a beam lattice
```

The 3MF files follow the core specification of the 3MF Consortium (1.4) and its
extensions: beam lattices (1.2) for the struts, exact and compact, the radius of each
strut and the spheres of its nodes; slices (1.0.2) for the contours of the layers;
toolpaths (1.0) for the paths of the beam or the nozzle, with the production extension that
they require; and a base material per body, for the bodies of several phases. The unit of a
file is that of the domain. `mg.io.read_3mf` reads a package back (its meshes, materials,
lattices, slices and toolpath), `morphogen.io.printing.read_3mf_bodies` its bodies, and
`mg.io.check_3mf` lists what in a package breaks the rules of the specifications.

## Toolpaths

`toolpath` cuts a part into the layers of a process and traces each: for a beam (powder
bed fusion, vat photopolymerization), contours at the compensation of its spot and hatches
turned by 67° from one layer to the next; for beads (material extrusion, directed energy
deposition), perimeters and an infill at +45° and -45° in turn. Material and binder jetting
print whole layers through a print head and have no toolpath.

```python
path = mg.printing.toolpath(part, "pbf_lb_m")  # the bcc lattice above
print(path)  # 333 layers of 0.03 mm, their contours and hatches
path.write("bcc_toolpath.3mf")  # with the Toolpath extension of 3MF
power = {"hatch": {"laserpower": 200, "laserspeed": 1000}}  # W, mm/s
mg.printing.toolpath(part, "pbf_lb_m", hatch=0.1, profiles=power)
```

The layer, the hatch distance, the angle, the contours, the perimeters and the density of
the infill are those of the process unless given; the profiles carry the parameters of the
Toolpath extension (powers and speeds of a machine, in W and mm/s). The Toolpath extension
is recent (1.0): the reference library lib3mf 2.5.0 does not read it yet, and the files are
checked against the specification (`check_3mf`).

The infill of beads follows a `pattern` ([theory notes](theory.md) §374): `zigzag` (lines
joined into one path, the default) or `lines`, which turn from layer to layer; `grid`,
`triangles`, `trihexagon`, `cubic`, `quarter_cubic`, `octet` and `gyroid`, whose directions
stay; `concentric`, the outline repeated inwards. All lay the density `infill`. `overlap` sets
how far the lines enter the last perimeter: 1 (the default) to its axis, 0 beside it.
`printed_solid` gives back the solid that the beads leave, gaps included, of a toolpath or
of a file of G-code: a morphology like any other, to measure, mesh or homogenize (§373). In
G-code each bead goes from the height of the nozzle down to what lies under its path, so that
a thicker first layer or a spiral are read as they are, and the filament pushed gives its
width. `bonded_width` and `bonded_height` say how
far the beads fuse with the layers above and below and with their neighbours; by default they
hold along the flats that touch.

```python
import numpy as np

block = mg.VoxelImage(np.ones((40, 40, 4), np.uint8), spacing=(0.2, 0.2, 0.2))
path = mg.printing.toolpath(block, "mex", unit="mm", pattern="cubic", infill=0.2)
beads = mg.printing.printed_solid(path, separate=True)  # 1: perimeters, 2: infill
image = beads.voxelize(voxel_size=0.1)
print((image.data > 0).mean(), (image.data == 2).mean())  # of the beads, of the infill
path.write("block.gcode", speed=50)  # mm/s
again = mg.printing.printed_solid("block.gcode")
```

The paths of a layer are printed in the order they are traced: the contours, then the
hatches or the infill line after line across the whole layer. In a lattice, each line
crosses many struts, and the moves between the paths can be longer than the paths. `order`
puts the paths in an order that shortens those moves, and `travel` gives their length:

```python
path.length(), path.travel()  # 136 m of contours and hatches, 277 m of moves between them
short = path.ordered()  # the same paths, 54 m of moves; or toolpath(part, ..., order="ranks")
```

The contours still come before the hatches or the infill. With `"ranks"` (the default of
`ordered`) they are traced from the boundary inwards, all the outer ones first; with
`"free"` those of all ranks mix, which saves more when there are several contours or
perimeters. A loop may start at another of its points, which moves the seam of a bead, and
the hatches no longer follow a zig-zag. The order of the paths of a beam also sets where
its heat accumulates: `order` looks at the length of the moves only. A program that reads
the 3MF file may order the paths again; G-code is printed as written.

A toolpath is also written as plain G-code (`.gcode`, `morphogen.io.gcode.write_gcode`), in
millimetres: the speeds of the profiles or `speed` (mm/s); for a beam, the source switched
around each path by `on` and `off` (`M3 S{power}` and `M5` by default; the power written as
given, in the units of the machine); for beads, the filament of their volume along `E`
(relative, or `extrusion="absolute"`), drawn back on the travels by `retract`; a wait
between layers by `dwell` (s). `mg.io.read_gcode` reads G-code back, as the printed paths
of each layer and the travels.

```python
path.write("bcc_toolpath.gcode", speed=1000, power=200)  # mm/s, the power of the machine
path.write("bcc_fan.gcode", speed=1000, power=255, on="M106 S{power}", off="M107")
back = mg.io.read_gcode("bcc_toolpath.gcode")  # back["layers"][0]["paths"]...
```

A wall deposited in one move that climbs without a stop, a spiral, has as many heights as
points: `read_gcode` cuts it into its turns, one per layer, whatever its section, and keeps
the heights of its points (`spiral_turns`). `mg.io.read_automationml` reads the toolpaths that
planners of directed energy deposition write in AutomationML (`.aml`, IEC 62714) into the same
layers and paths, with the speed and the power of each track, the dwells and the other
parameters (§364).

The commands of a laser are also written point by point (`.csv`, a file per layer, or
`.h5`; `morphogen.io.xypt.write_xypt`): the position of the beam, its power and the
triggers of the instruments every 10 µs, the format in which NIST publishes the builds of
its testbed. The beam runs at constant speed wherever its power is on, reaches this speed
before each path and brakes after it, and passes the sharp corners with the power off
([theory notes](theory.md) §372). `mg.io.read_xypt` reads such files, NIST's zip archives
included, and `mg.io.xypt_toolpath` makes them a toolpath again. The files are large: 3 MB
a layer for this lattice, 1 GB in all.

```python
path.write("bcc_commands.h5", speed=800, power=195)  # mm/s, W; acceleration=1e6 mm/s²
commands = mg.io.read_xypt("bcc_commands.h5", layers=[1])  # its paths, speeds and powers
mg.io.xypt_toolpath(commands)
```

## The environmental impact of a part

`Footprint` adds the impact of making the materials of a part to that of the electricity of its print, and
`compare_footprints` sets this impact beside what the part does:

```python
from morphogen.printing import Footprint, compare_footprints

grid = "germany_electricity"  # or {"GWP": 0.05, ...}, the factors of your supplier per kWh
plain = Footprint("plain", {"PLA": (4.92e-3, "pla")}, time=2248, power=80, electricity=grid)
stayed = Footprint("stayed", {"PLA": (6.49e-3, "pla")}, time=2814, power=80, electricity=grid)
filled = Footprint(
    "filled",
    {"PLA": (4.92e-3, "pla"), "fill": (9.53e-3, "mycelium_hemp")},
    time=2248,
    power=80,
    electricity=grid,
)
print(plain)
print(compare_footprints([plain, stayed, filled], [88.0, 934.0, 254.0], exponent=3))
```

The masses are in kg, the time in seconds and the mean power in watts. The electricity makes 92 % of the CO₂ of
the plain lattice and its polymer 8 %: a shorter print or a cleaner grid counts more than a lighter part.

Read the columns "equal mass" and "equal GWP" before the ratio of the load to the impact. They compare each part with the plain lattice
made thicker until it weighs, or emits, as much, and values above 1 mean that the part is better. The filled lattice, 2.4
times better per CO₂, bears a ninth of what a plain lattice of its mass would. `exponent` says how the
performance of the reference grows with its mass: 3 for walls that buckle, 2 for round struts, 1 for a stiffness.

The factors of polylactide and of the composite of hemp and mycelium come from published assessments; those of the electricity are deduced from
one of them (`FACTORS` gives the sources). The use and the end of life of the part, the machine itself and the prints that fail are left
out. The theory is in §497 of the [theory notes](theory.md).

## In configurations and on the command line

```yaml
printability:                  # the checks of each realization by a process
  process: pbf_lb_m
  fixes: [trapped, islands]    # the part made printable: <name>_printable.3mf
  min_wall: 0.3 mm             # a limit of one's own
outputs:
  surface: [stl, 3mf]          # the surface of the solid of each realization
  beams: true                  # its struts as a 3MF beam lattice (unions of spherocylinders)
  toolpath: true               # its toolpath as 3MF, for the process above; or its options:
                               # {process: mex, infill: 0.2, pattern: gyroid}
```

The report goes to `<name>_printability.json` (and that of the part made printable to
`<name>_printability_fixed.json`), its values to the results of the run
(`printability.printable`, `printability.process.walls`, `printability.process.walls_passed`
...); `strict: true` stops the run at a part that is not printable. Without `process`, the
section measures the realizations on the voxels of the run ([measures](measures.md)). In
the interface, the tool *Printability by a process* of the tab *Additive manufacturing*
does the same for a morphology of the workspace, with the sections of the map of its
faults and an archive of its files. On the command line:

```text
morphogen printability --list
morphogen printability --literature --process bjt  # its limits against the literature
morphogen printability lattice.yaml --process lpbf --report report.json --map faults.vti
morphogen printability lattice.yaml --fix trapped islands --output part.3mf --strict
```
