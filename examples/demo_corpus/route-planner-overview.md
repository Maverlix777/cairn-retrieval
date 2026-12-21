# Route planner overview

The route planner turns the parcels of one depot into driver routes every night at 02:00. It minimises total driving time while respecting delivery windows and a maximum of 90 parcels per driver.

Inputs are the parcel list, the driver roster and a travel time matrix that is refreshed weekly from public road data. Outputs are routes, which drivers receive in the mobile app at 05:30.

When the planner cannot satisfy all windows it relaxes the narrowest windows first and marks the affected parcels, so that dispatchers can call the customers.
