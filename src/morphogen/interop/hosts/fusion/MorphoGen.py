"""morphoGen in Autodesk Fusion: the command *morphoGen infill* (Design workspace, Solid
tab, Create panel) fills a solid body with an architecture of morphoGen (a TPMS, a strut
lattice or a spinodoid) inside a shell, and brings the part back as a mesh body or as a
STEP solid.

The body is exported as STL into a folder of its own with a request; morphoGen runs in its
own Python (``settings.json``, written by ``morphogen cad install fusion``) through
``morphogen_bridge``, and the part it writes is imported (see :mod:`morphogen.interop.cad`).
"""

import os
import sys
import traceback

import adsk.core
import adsk.fusion

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import morphogen_bridge as bridge

CMD_ID = "morphogenInfill"
PANEL_ID = "SolidCreatePanel"
RESOURCES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "resources")
#: The handlers kept alive while the add-in runs
_handlers = []
_app = None
_ui = None


def run(context):
    global _app, _ui
    try:
        _app = adsk.core.Application.get()
        _ui = _app.userInterface
        definition = _ui.commandDefinitions.itemById(CMD_ID)
        if not definition:
            definition = _ui.commandDefinitions.addButtonDefinition(
                CMD_ID, "morphoGen infill",
                "Fill a body with a TPMS, a strut lattice or a spinodoid of morphoGen",
                RESOURCES)  # fmt: skip
        created = _CreatedHandler()
        definition.commandCreated.add(created)
        _handlers.append(created)
        panel = _ui.allToolbarPanels.itemById(PANEL_ID)
        if panel and not panel.controls.itemById(CMD_ID):
            panel.controls.addCommand(definition)
    except Exception:
        if _ui:
            _ui.messageBox("morphoGen: the add-in could not start\n" + traceback.format_exc())


def stop(context):
    try:
        panel = _ui.allToolbarPanels.itemById(PANEL_ID)
        control = panel.controls.itemById(CMD_ID) if panel else None
        if control:
            control.deleteMe()
        definition = _ui.commandDefinitions.itemById(CMD_ID)
        if definition:
            definition.deleteMe()
    except Exception:
        if _ui:
            _ui.messageBox("morphoGen: the add-in could not stop\n" + traceback.format_exc())


def _is_lattice(name):
    return name not in [n for n, _ in bridge.ARCHITECTURES[:8]] + ["spinodoid"]


class _CreatedHandler(adsk.core.CommandCreatedEventHandler):
    def notify(self, args):
        try:
            command = adsk.core.Command.cast(args.command)
            inputs = command.commandInputs
            body = inputs.addSelectionInput("body", "Body", "The solid body to fill")
            body.addSelectionFilter("SolidBodies")
            body.setSelectionLimits(1, 1)
            arch = inputs.addDropDownCommandInput(
                "architecture", "Architecture", adsk.core.DropDownStyles.TextListDropDownStyle
            )
            for k, (_, label) in enumerate(bridge.ARCHITECTURES):
                arch.listItems.add(label, k == 0, "")
            variant = inputs.addDropDownCommandInput(
                "variant", "Solid", adsk.core.DropDownStyles.TextListDropDownStyle
            )
            for k, (_, label) in enumerate(bridge.VARIANTS):
                variant.listItems.add(label, k == 0, "")
            inputs.addValueInput(
                "cell_size", "Cell size", "mm", adsk.core.ValueInput.createByString("5 mm")
            )
            inputs.addFloatSpinnerCommandInput(
                "fraction", "Volume fraction", "", 0.02, 0.9, 0.01, 0.2
            )
            inputs.addValueInput(
                "shell", "Shell", "mm", adsk.core.ValueInput.createByString("0.8 mm")
            )
            inputs.addIntegerSpinnerCommandInput("resolution", "Resolution", 32, 512, 16, 128)
            result = inputs.addDropDownCommandInput(
                "result", "Result", adsk.core.DropDownStyles.TextListDropDownStyle
            )
            result.listItems.add("Mesh body", True, "")
            result.listItems.add("Solid (STEP)", False, "")
            inputs.addBoolValueInput("printability", "Check the printability", True, "", True)
            inputs.addBoolValueInput("hide", "Hide the body filled", True, "", True)
            executed = _ExecuteHandler()
            command.execute.add(executed)
            _handlers.append(executed)
            changed = _ChangedHandler()
            command.inputChanged.add(changed)
            _handlers.append(changed)
        except Exception:
            _ui.messageBox("morphoGen:\n" + traceback.format_exc())


class _ChangedHandler(adsk.core.InputChangedEventHandler):
    def notify(self, args):
        try:
            if args.input.id != "architecture":
                return
            inputs = args.inputs
            index = inputs.itemById("architecture").selectedItem.index
            name = bridge.ARCHITECTURES[index][0]
            inputs.itemById("variant").isVisible = not _is_lattice(name)
        except Exception:
            _ui.messageBox("morphoGen:\n" + traceback.format_exc())


class _ExecuteHandler(adsk.core.CommandEventHandler):
    def notify(self, args):
        progress = None
        try:
            inputs = args.command.commandInputs
            body = adsk.fusion.BRepBody.cast(inputs.itemById("body").selection(0).entity)
            design = adsk.fusion.Design.cast(_app.activeProduct)
            architecture = bridge.ARCHITECTURES[inputs.itemById("architecture").selectedItem.index][
                0
            ]
            variant = bridge.VARIANTS[inputs.itemById("variant").selectedItem.index][0]
            as_mesh = inputs.itemById("result").selectedItem.index == 0
            folder = bridge.new_folder("morphogen_fusion_")
            stl = os.path.join(folder, "body.stl")
            exporter = design.exportManager
            options = exporter.createSTLExportOptions(body, stl)
            options.isBinaryFormat = True
            options.meshRefinement = adsk.fusion.MeshRefinementSettings.MeshRefinementHigh
            exporter.execute(options)
            box = body.boundingBox  # centimetres
            lower = [10.0 * box.minPoint.x, 10.0 * box.minPoint.y, 10.0 * box.minPoint.z]
            upper = [10.0 * box.maxPoint.x, 10.0 * box.maxPoint.y, 10.0 * box.maxPoint.z]
            data = bridge.request(
                "body.stl",
                architecture,
                10.0 * inputs.itemById("cell_size").value,
                inputs.itemById("fraction").value,
                variant,
                10.0 * inputs.itemById("shell").value,
                inputs.itemById("resolution").value,
                formats=["stl"] if as_mesh else ["step"],
                unit="millimeter",
                box=[lower, upper],
                printability={"build": "+z"} if inputs.itemById("printability").value else None,
            )
            path = bridge.write_request(folder, data)
            progress = _ui.createProgressDialog()
            progress.isCancelButtonShown = True
            progress.show("morphoGen", "%v % - filling the body", 0, 100, 0)

            def report(fraction, text):
                progress.progressValue = int(100 * fraction)
                progress.message = "%v % - " + text
                adsk.doEvents()

            result = bridge.run(path, progress=report, cancelled=lambda: progress.wasCancelled)
            progress.hide()
            progress = None
            root = design.rootComponent
            if as_mesh:
                units = adsk.fusion.MeshUnits.MillimeterMeshUnit
                if design.designType == adsk.fusion.DesignTypes.ParametricDesignType:
                    base = root.features.baseFeatures.add()
                    base.startEdit()
                    root.meshBodies.add(result["files"]["stl"], units, base)
                    base.finishEdit()
                else:
                    root.meshBodies.add(result["files"]["stl"], units)
            else:
                importer = _app.importManager
                step = importer.createSTEPImportOptions(result["files"]["step"])
                importer.importToTarget(step, root)
            if inputs.itemById("hide").value:
                body.isLightBulbOn = False
            _ui.messageBox(bridge.summary(result), "morphoGen")
        except bridge.Cancelled:
            progress.hide()
        except bridge.MorphogenError as error:
            progress.hide()
            _ui.messageBox("morphoGen: the infill failed\n" + str(error), "morphoGen")
        except Exception:
            if progress is not None:
                progress.hide()
            _ui.messageBox("morphoGen: the infill failed\n" + traceback.format_exc())
