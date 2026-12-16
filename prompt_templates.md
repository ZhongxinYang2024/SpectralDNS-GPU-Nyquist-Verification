# Prompt templates for the manual workflow

Use the first template to request an initial implementation and the second to request a revision after testing. 
Sections 1 and 4 of the [Nyquist example](workflow.md) illustrate the two templates with prompts from the development record.

## Initial implementation request

> Implement [operation] in [module or function]. On [domain and grids], compute [discrete operation] using [numerical method]. Follow [storage layout, indexing conventions, and transform normalization]. Preserve [input/output interface].

## Diagnostic feedback and revision request

> For [candidate], [passing check and result]. In [failing check and conditions], [observed failure]. Inspection shows [relevant implementation detail or suspected cause]. Revise [specific part] to [required behavior] while preserving [interface].

