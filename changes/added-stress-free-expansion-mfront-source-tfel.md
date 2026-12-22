The stress-free expansion of an MFront source, as TFEL 5.2's `mfront-query` answers it
(`stress_free_expansion`; None before 5.2): the Abaqus inputs of finite strains refuse a
user's law that declares one (MFront's abaqus interface drops it in finite strains), and
a material that expands while its MFront behaviour computes no expansion warns that its
own is not applied along the paths.
