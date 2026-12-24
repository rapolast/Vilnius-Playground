-- Vilnius hooks for BeamNG.Earth (2026-12-09, round 32): our own modScript, so an upstream update (which replaces
-- scripts/beamng_earth/modScript.lua, roads.lua, core.lua...) cannot drop it. vilniushooks.lua checks whether the
-- Vilnius lines are still inside the upstream files and does their work itself where they are gone.
setExtensionUnloadMode('beamngEarth_vilniushooks', 'manual')
-- Vilnius QA snapshot (round 39): Ctrl+Shift+F9 saves screenshot + position + logs (vilniusqa.lua).
setExtensionUnloadMode('beamngEarth_vilniusqa', 'manual')
-- Vilnius sky look (round 47): cooler sun/ambient, less haze inside Lithuania (vilniuslook.lua).
setExtensionUnloadMode('beamngEarth_vilniuslook', 'manual')
-- Driveable passthroughs (2026-12-22): cut building collision for the arches under Vilnius buildings (vilniuspassthroughs.lua).
setExtensionUnloadMode('beamngEarth_vilniuspassthroughs', 'manual')
