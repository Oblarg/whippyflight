1.0.0 Requirements

Whippyflight itself is firmware-neutral, but our first target for integration is Betaflight; the Betaflight plugin reaching acceptable pilot UX defines our first release.

- Betaflight configurator can control entire workflow; no CLI interaction needed
  - Includes building and flashing firmware
- Useful betaflight rates/RX features are preserved
- Tested platforms span typical physical scales of drones that typically use betaflight

TBD:

- Do we bump the Rust crates to 1.0.0?

2.0.0 Requirements

Whippyflight major versions will likely correspond to additions of new firmware plugins. Arducopter is a reasonable next target after Betaflight, and is our putative second major release.

It is expected that, in the process of adding a second firmware plugin, it will be found that many features that live in the Betaflight plugin co-occur in some form in the Arducopter plugin. 