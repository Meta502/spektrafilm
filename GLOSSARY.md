# Spektrafilm

Spektrafilm models analog photography from measured spectral data: a camera
image is exposed onto a virtual negative, printed through a virtual enlarger,
and scanned back to digital. The repository holds the Python reference model,
and the Rust production pipeline.

## Language

### Materials

**Film stock**:
A photographic film — negative or reversal — defined by its datasheet data and
used as the virtual negative material. The same term covers cinema stocks
(Vision3), still stocks (Portra) and measured monochrome stocks (Double-X,
Tri-X).
_Avoid_: film (overloaded with roll and the medium itself)

**Print stock**:
The photographic paper or print film the developed negative is projected onto,
e.g. Endura papers, Vision 2383 print film, or the Kodak 2302 B&W print film.
_Avoid_: paper (excludes print films such as 2383 and 2302)

**Datasheet data**:
Spectral sensitivities, characteristic curves and dye densities digitized from
manufacturer datasheets or measured reference packs; the physical ground truth
defining each stock.
_Avoid_: profile (overloaded with color profiles)

### The simulation pipeline

**Pipeline**:
The simulation path from scene image to final image: expose the negative,
develop it into dye densities, print it through the enlarger, then scan the
print. Linear light in, linear light out.
_Avoid_: renderer

**Pipeline profile**:
The saved-frame fidelity contract. **MobileBalanced revision 1** is the bounded
production profile; its stages and numerical revision are versioned and
validated against Reference. **Reference** remains the scientific oracle and
gate path. A slow execution, unsupported operation, or driver failure never
changes the selected profile as a fallback.
_Avoid_: quality setting, performance mode, automatic fallback, profile switch

**MobileBalanced revision 1**:
The only app-visible saved-frame development path: Mallett recovery, fast
statistics, no enlarger/scanner LUT, gamut compression off, and the bounded
portable stage graph. 2048 is the validated geometry; 3072 is admitted only when
the native planner reports enough device memory for the current recipe; full
sensor is disabled in the app. The live-look pointwise bake remains separate.
_Avoid_: Reference fallback, Balanced quality profile

**Device epoch**:
A logical device's usable execution lifetime and the ownership domain for its
resources. Device loss, an unrecoverable timeout, or invalid trusted output
poisons that epoch. Work must abandon it rather than resume its intermediate
state; a later explicit request starts a new epoch from the original Negative.
_Avoid_: retry state, persistent frame scratch

**Negative**:
The exposed and developed film. In the pipeline it is the virtual emulsion
stage; in the camera app it is the captured camera original (DNG, or JPEG in
fallback) that plays its role — deleting negatives makes re-development
impossible.

**Density**:
The light-blocking of a developed layer, in log units. Density is the central
physical quantity carried between pipeline stages.

**Characteristic curve**:
A layer's log-exposure-to-density response, taken from the stock's datasheet
data.

**Couplers**:
Chemicals released or consumed during development alongside the dyes. Masking
couplers give developed film its orange cast and correct dye cross-talk; DIR
couplers inhibit nearby development, raising saturation, contrast and edge
acutance.

**Halation**:
Light scattering inside the emulsion and bouncing off the film base back into
it, forming warm halos around highlights.

**Grain**:
The stochastic particle structure of the emulsion, simulated on the negative.

**Diffusion filter**:
A soft-focus filter family (Pro-Mist, Black Pro-Mist, Glimmerglass, Cinebloom)
mounted on the virtual camera lens or enlarger, blooming highlights into a
halo.

**Glare**:
Veiling stray light that gently lifts shadows across the whole image, modeled
at the negative and print stages.

**Preflash**:
A faint, uniform exposure applied to the print before the image exposure,
compressing highlights.

**Input adjustment**:
A per-pixel grade of the scene image — brightness in EV, contrast around
middle grey, and saturation — applied after metering and before the negative
is exposed, so film, halation and grain respond to the graded scene rather
than to a look applied after development.

**Sensor chroma denoise**:
An explicit, default-off pre-film cleanup that smooths only the chroma
components of the scene image using luma as an edge guide. It is distinct from
film grain: grain is added later on the negative. In the camera app it is a
Balanced-only roll setting, never a hidden capture-side filter.

**Enlarger**:
The projection stage that prints the developed negative through an illuminant
and dichroic yellow/magenta filtration, with its own exposure controls.

**Print**:
The image formed on the print stock by the enlarger.

**Scanner**:
The final stage, converting the physical print back into output RGB.
