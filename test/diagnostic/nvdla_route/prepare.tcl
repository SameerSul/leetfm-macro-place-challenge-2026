set design /source/Flows/NanGate45/nvdla
set ng /source/Enablements/NanGate45
read_lef $ng/lef/NangateOpenCellLibrary.tech.lef
read_lef $ng/lef/NangateOpenCellLibrary.macro.mod.lef
read_lef $ng/lef/fakeram45_256x64.lef
read_liberty $ng/lib/NangateOpenCellLibrary_typical.lib
read_liberty $ng/lib/fakeram45_256x64.lib
read_verilog $design/netlist/NV_NVDLA_partition_c.v
link_design NV_NVDLA_partition_c
read_def -floorplan_initialize $design/def/NV_NVDLA_partition_c_fp_placed_macros.def
write_db /work/nvdla.odb
