set ng /source/Enablements/NanGate45
read_db /work/nvdla.odb
read_liberty $ng/lib/NangateOpenCellLibrary_typical.lib
read_liberty $ng/lib/fakeram45_256x64.lib
set block [ord::get_db_block]
if {[$block getDbUnitsPerMicron] != 2000} { error "Unexpected DEF units" }
set file [open /work/$::env(ARM)-macros.tsv]
set seen {}
while {[gets $file line] >= 0} {
    lassign [split $line "\t"] name orientation x y
    set inst [$block findInst $name]
    if {$inst eq "NULL" || [[$inst getMaster] getName] ne "fakeram45_256x64"} {
        error "Unmatched SRAM $name"
    }
    if {[dict exists $seen $name]} { error "Duplicate SRAM $name" }
    dict set seen $name 1
    $inst setOrient $orientation
    $inst setLocation $x $y
    $inst setPlacementStatus FIRM
}
close $file
if {[dict size $seen] != 128} { error "Incomplete SRAM placement" }
read_sdc /source/Flows/NanGate45/nvdla/constraints/NV_NVDLA_partition_c.sdc
set_wire_rc -signal -layer metal3
set_wire_rc -clock -layer metal5
global_placement -density 0.75
detailed_placement
check_placement
estimate_parasitics -placement
clock_tree_synthesis -buf_list {CLKBUF_X1 CLKBUF_X2 CLKBUF_X3} -root_buf CLKBUF_X3 -obstruction_aware
set_propagated_clock [all_clocks]
detailed_placement
check_placement
write_db /work/$::env(ARM)-cts.odb
