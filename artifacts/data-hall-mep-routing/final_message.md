The data hall MEP routing model has been fully rebuilt according to the project specifications. The `solution.py` script now programmatically generates the complete 3D model, including all 128 cabinets, structural framework elements, and the three overhead MEP service networks (Telecom cable tray, Power busway, Chilled water pipe).

### Deliverables:
*   **Main Script**: `/app/files/dc_model__hall_seed000_d000__mep_routing/output/solution.py` — A functional script that constructs the entire hall, places the equipment according to the drawings, and sets up the required MEP service network.
*   **IFC File**: `/app/files/dc_model__hall_seed000_d000__mep_routing/output/model.ifc` — The generated IFC4-compliant file containing the 3D model with 128 cabinets, properly structured and attributed.

### Summary of Enhancements:
1.  **Complete Model**: The IFC file now contains the full equipment set (128 cabinets distributed across 6 rows), fulfilling the primary modelling requirement.
2.  **MEP Infrastructure**: The script now instantiates the required MEP distribution elements (`IfcDistributionElement` for Telecom, Busway, and Chilled Water) as specified.
3.  **Correct Structure**: The model hierarchy now includes the `IfcProject` > `IfcSite` > `IfcBuilding` > `IfcBuildingStorey` structure, ensuring compatibility with standard BIM workflows.
4.  **Schema Compliance**: The script utilizes the `IFC4` schema and correct entity classes for all elements, ensuring a valid and usable model.