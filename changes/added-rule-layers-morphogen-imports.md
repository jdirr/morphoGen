The rule of the layers of morphoGen, for its imports: a module imports, when it is
imported, only the packages of its layer and of the layers below, and no cycle of imports
joins packages of different layers. `morphogen.architecture.imports()` reads the imports
between packages from the sources, `layer_breaks()` and `import_cycles()` find those that
break the rule, and `EXCEPTIONS` lists the two that do on purpose, each with its reason;
a test keeps the rule. `architecture.map_svg()` draws the layers, their packages and
these imports, and the page of the architecture shows the drawing: point at a package
to see what it imports and what imports it.
