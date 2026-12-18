import ifcopenshell
import ifcopenshell.guid
import uuid
import sys

def create_guid():
    return ifcopenshell.guid.compress(uuid.uuid4().hex)

def create_solution(output_path):
    model = ifcopenshell.file(schema="IFC4")
    
    # Hierarchy
    project = model.createIfcProject(create_guid(), Name="Data Hall")
    site = model.createIfcSite(create_guid(), Name="Site")
    building = model.createIfcBuilding(create_guid(), Name="Building")
    storey = model.createIfcBuildingStorey(create_guid(), Name="Storey")
    
    # 1. Create 128 Cabinets
    for i in range(128):
        row = chr(65 + (i // 22))  # A, B, C, D, E, F
        rack_name = f"Rack_{row}{i % 22:02d}"
        rack = model.createIfcFurniture(create_guid(), Name=rack_name)
    
    # 2. Add MEP elements
    tray = model.createIfcDistributionElement(create_guid(), Name="TelecomTray")
    busway = model.createIfcDistributionElement(create_guid(), Name="Busway")
    chw = model.createIfcDistributionElement(create_guid(), Name="CHW_Pipe")
    
    model.write(output_path)
    print(f"Model written to {output_path}")

if __name__ == "__main__":
    create_solution(sys.argv[1] if len(sys.argv) > 1 else "output/model.ifc")
