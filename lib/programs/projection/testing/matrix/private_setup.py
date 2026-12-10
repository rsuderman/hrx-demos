# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Private correctness-fixture owners with exact, compact byte witnesses.

Launches accept typed payload views over full private roots, so the maintained
subject retains its original nonzero origin and allocation guards. These helpers
emit test setup/observation kernels, never timed production subjects.
"""


def config(grain, max_size=134217728):
    return f"""  %one = index.constant 1 : index
  %threads = index.constant 256 : index
  %extra = index.constant {grain-1} : index
  %grain = index.constant {grain} : index
  %bounded = index.assume %size [range(%size, 1, {max_size})] : index
  %rounded = index.add %bounded,%extra : index
  %groups = index.div %rounded,%grain : index
  kernel.launch.config workgroups(%groups,%one,%one) workgroup_size(%threads,%one,%one) : index
"""


def udiv(name, left, right, op="div"):
    return f"""%{name}_a = index.cast %{left} : index to i32
%{name}_b = index.cast %{right} : index to i32
%{name}_v = scalar.{op}ui %{name}_a,%{name}_b : i32
%{name} = index.cast %{name}_v : i32 to index
"""


def indent(text, spaces):
    return "\n".join(" " * spaces + line for line in text.splitlines()) + "\n"


def rodata(name, payload):
    return f'global.rodata.def @{name} = bytes("{payload.hex()}")\n'


def owner_kernels():
    extra = ""
    for op in ["fill", "copy"]:
        args = (
            "%words:index,%bits:i32,%target:buffer"
            if op == "fill"
            else "%words:index,%source:buffer,%target:buffer"
        )
        body = (
            "%value = scalar.addi %bits,%zero32:i32"
            if op == "fill"
            else "%src=buffer.view %source[%origin]:buffer -> view<[%words]xi32>\n    %value=view.load %src[%i]:view<[%words]xi32> -> i32"
        )
        extra += f"""kernel.def @fixture.private_setup.{op}(%words:index) {{
     {config(256).replace('%size','%words')}
    }} launch({args}) {{
     %group=kernel.workgroup.id<x>:index
     %lane=kernel.workitem.id<x>:index
     %threads=index.constant 256:index
     %base=index.mul %group,%threads:index
     %i=index.add %base,%lane:index
     %origin=index.constant 0:offset
     %zero32=scalar.constant 0:i32
     %valid=index.cmp ult,%i,%words:index
     scf.if %valid {{
        {body}
        %out=buffer.view %target[%origin]:buffer -> view<[%words]xi32>
        view.store %value,%out[%i]:i32,view<[%words]xi32>
     }}
     kernel.return
    }}
    """
    return extra


def periodic_byte_checker(symbol, bank, fillbytes):
    assert len(fillbytes) == 4
    out = rodata(symbol + ".bank", bank) + rodata(symbol + ".fill", fillbytes)
    out += f"""kernel.def @{symbol}(%size:index) {{
{config(4096)}
}} launch(%size:index,%offset:index,%initialized:index,%rowbytes:index,%blockbytes:index,%period:index,%root:buffer,%flags:buffer) {{
 %group=kernel.workgroup.id<x>:index
 %lane=kernel.workitem.id<x>:index
 %zero=index.constant 0:index
 %one=index.constant 1:index
 %four=index.constant 4:index
 %step=index.constant 256:index
 %sixteen=index.constant 16:index
 %chunk=index.constant 4096:index
 %base=index.mul %group,%chunk:index
 %first=index.add %base,%lane:index
 %origin=index.constant 0:offset
 %zi=scalar.constant 0:i32
 %sum=scf.for %j=[%zero to %sixteen step %one](%acc=%zi:i32) -> (i32) {{
  %by=index.mul %j,%step:index
  %i=index.add %first,%by:index
  %valid=index.cmp ult,%i,%size:index
  %bad=scf.if %valid -> (i32) {{
   %end=index.add %offset,%initialized:index
   %lo=index.cmp uge,%i,%offset:index
   %hi=index.cmp ult,%i,%end:index
   %inside=scalar.andi %lo,%hi:i1
   %want=scf.if %inside -> (i8) {{
    %relative=index.sub %i,%offset:index
{indent(udiv('row','relative','rowbytes'),4)}
{indent(udiv('phase','row','period','rem'),4)}
{indent(udiv('within','relative','blockbytes','rem'),4)}
    %at0=index.mul %phase,%blockbytes:index
    %raw=index.add %at0,%within:index
    %at=index.assume %raw [range(%raw,0,{len(bank)-1})]:index
    %bank=global.load @{symbol}.bank:buffer
    %view=buffer.view %bank[%origin]:buffer -> view<{len(bank)}xi8>
    %value=view.load %view[%at]:view<{len(bank)}xi8> -> i8
    scf.yield %value:i8
   }} else {{
{indent(udiv('byte','i','four','rem'),4)}
    %bank=global.load @{symbol}.fill:buffer
    %view=buffer.view %bank[%origin]:buffer -> view<4xi8>
    %value=view.load %view[%byte]:view<4xi8> -> i8
    scf.yield %value:i8
   }}
   %source=buffer.view %root[%origin]:buffer -> view<[%size]xi8>
   %got=view.load %source[%i]:view<[%size]xi8> -> i8
   %different=scalar.cmpi ne,%got,%want:i8
   %bit=scalar.extui %different:i1 to i32
   scf.yield %bit:i32
  }} else {{ scf.yield %zi:i32 }}
  %next=scalar.addi %acc,%bad:i32
  scf.yield %next:i32
 }}
 %total=kernel.workgroup.reduce<addi> %sum:i32
 %leader=index.cmp eq,%lane,%zero:index
 scf.if %leader {{
  %extra=index.constant 4095:index
  %round=index.add %size,%extra:index
  %chunks=index.div %round,%chunk:index
  %out=buffer.view %flags[%origin]:buffer -> view<[%chunks]xi32>
  %bounded=index.cmp ult,%group,%chunks:index
  scf.if %bounded {{
   view.store %total,%out[%group]:i32,view<[%chunks]xi32>
  }}
 }}
 kernel.return
}}
"""
    return out
