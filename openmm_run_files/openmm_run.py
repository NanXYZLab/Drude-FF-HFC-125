#from openmm.app import *
#from openmm import *
#from openmm.unit import *
#from sys import stdout
#from simtk.unit import *

from __future__ import print_function
import argparse
import sys
import os

from omm_readinputs import *
from omm_readparams import *
from omm_vfswitch import *
from omm_barostat import *
from omm_restraints import *

from simtk.unit import *
from simtk.openmm import *
from simtk.openmm.app import *


# --- custom reporter (PUT IT HERE) ---
class PressureReporter:
    def __init__(self, file, reportInterval, barostat):
        self._out = file
        self._reportInterval = reportInterval
        self._pressure_barostat = pressure_barostat

    def describeNextReport(self, simulation):
        steps = self._reportInterval - simulation.currentStep % self._reportInterval
        return {"steps": steps, "periodic": None, "include": []}

    def report(self, simulation, state):
        pressure = self._pressure_barostat.computeCurrentPressure(simulation.context)
        self._out.write(f"{simulation.currentStep}\t{pressure}\n")
        self._out.flush()



parser = argparse.ArgumentParser()
parser.add_argument('-i', dest='inpfile', help='Input parameter file', required=True)
parser.add_argument('-p', dest='psffile', help='Input CHARMM PSF file', required=True)
parser.add_argument('-c', dest='crdfile', help='Input CHARMM CRD file', required=True)
parser.add_argument('-t', dest='toppar', help='Input CHARMM-GUI toppar stream file', required=True)
parser.add_argument('-b', dest='sysinfo', help='Input CHARMM-GUI sysinfo stream file (optional)', default=None)
parser.add_argument('-icrst', metavar='RSTFILE', dest='icrst', help='Input CHARMM RST file (optional)', default=None)
parser.add_argument('-irst', metavar='RSTFILE', dest='irst', help='Input restart file (optional)', default=None)
parser.add_argument('-ichk', metavar='CHKFILE', dest='ichk', help='Input checkpoint file (optional)', default=None)
parser.add_argument('-opdb', metavar='PDBFILE', dest='opdb', help='Output PDB file (optional)', default=None)
parser.add_argument('-orst', metavar='RSTFILE', dest='orst', help='Output restart file (optional)', default=None)
parser.add_argument('-ochk', metavar='CHKFILE', dest='ochk', help='Output checkpoint file (optional)', default=None)
parser.add_argument('-odcd', metavar='DCDFILE', dest='odcd', help='Output trajectory file (optional)', default=None)
parser.add_argument("-opress", default="pressure.dat")
parser.add_argument("-zshift",type=float,default=0.0,help="Shift positions in z direction by this many nm after reading restart")
args = parser.parse_args()

print("Loading parameters")
inputs = read_inputs(args.inpfile)
params = read_params(args.toppar)
psf = read_top(args.psffile)
crd = read_crd(args.crdfile)
if args.sysinfo:
    psf = read_box(psf, args.sysinfo)
else:
    psf = gen_box(psf, crd)

'''
params = read_params('toppar.str')
psf = CharmmPsfFile('./files/sod_acet.drude.xplor.psf')
crd = CharmmCrdFile('./files/sod_acet_min_drude.crd')
psf.setBox(48.000*angstrom,48.000*angstrom,99.67719692950000*angstrom)

system = psf.createSystem(params,
                          nonbondedMethod = PME,
                          nonbondedCutoff = 1.2*nanometers,
                          switchDistance  = 1.0*nanometers,
                          constraints = AllBonds,
                          ewaldErrorTolerance=0.0001)

'''

# Build system
if inputs.vdw == 'Switch':
    system = psf.createSystem(params, nonbondedMethod=inputs.coulomb,
                              nonbondedCutoff=inputs.r_off*nanometers,
                              switchDistance=inputs.r_on*nanometers,
                              constraints=inputs.cons,
                              ewaldErrorTolerance=inputs.ewald_Tol)
    for force in system.getForces():
        if isinstance(force, NonbondedForce): force.setUseDispersionCorrection(True)
        if isinstance(force, CustomNonbondedForce) and force.getNumTabulatedFunctions() == 2:
            force.setUseLongRangeCorrection(True)
elif inputs.vdw == 'Force-switch':
    system = psf.createSystem(params, nonbondedMethod=inputs.coulomb,
                              nonbondedCutoff=inputs.r_off*nanometers,
                              constraints=inputs.cons,
                              ewaldErrorTolerance=inputs.ewald_Tol)
    system = vfswitch(system, psf, inputs)
elif inputs.vdw == 'LJPME':
    system = psf.createSystem(params, nonbondedMethod=inputs.coulomb,
                              nonbondedCutoff=inputs.r_off*nanometers,
                              constraints=inputs.cons,
                              ewaldErrorTolerance=inputs.ewald_Tol)

if inputs.pcouple == 'yes': system, pressure_barostat = add_barostat(system, inputs)
if inputs.rest == 'yes':    system = restraints(system, psf, crd, inputs)


integrator = DrudeLangevinIntegrator(inputs.temp*kelvin, inputs.fric_coeff/picosecond, inputs.drude_temp*kelvin, inputs.drude_fric_coeff/picosecond, inputs.dt*picoseconds)
integrator.setMaxDrudeDistance(inputs.drude_hardwall) # Drude Hardwall

system.getForce(6).setCutoffDistance(1.2*nanometer)
system.getForce(6).getCutoffDistance()




'''yiling original code
barostat = MonteCarloAnisotropicBarostat( (1.0, 1.0, 1.0)*bar, 298.0*kelvin, False, False, True, 100 )
system.addForce(barostat)
'''

platform = Platform.getPlatformByName('CUDA')
prop = dict(CudaPrecision='mixed')

simulation = Simulation(psf.topology, system, integrator, platform, prop)
simulation.context.setPositions(crd.positions)


if args.icrst:
    charmm_rst = read_charmm_rst(args.icrst)

    positions = charmm_rst.positions
    zshift = 12.5 * unit.nanometer

    shifted_positions = []
    for pos in positions:
        shifted_positions.append(
            unit.Quantity(
                (pos.x, pos.y, pos.z + zshift),
                unit.nanometer
            )
        )
    print(positions)
    print(shifted_positions)
    simulation.context.setPositions(shifted_positions)
    #simulation.context.setPositions(charmm_rst.positions)
    simulation.context.setVelocities(charmm_rst.velocities)
    simulation.context.setPeriodicBoxVectors(charmm_rst.box[0], charmm_rst.box[1], charmm_rst.box[2])

if args.irst:
    with open(args.irst, 'r') as f:
        simulation.context.setState(XmlSerializer.deserialize(f.read()))

    if args.zshift != 0.0:
        state = simulation.context.getState(
            getPositions=True,
            enforcePeriodicBox=False
        )

        positions = state.getPositions(asNumpy=True)

        zshift = args.zshift * unit.nanometer

        positions[:, 2] += zshift

        simulation.context.setPositions(positions)

        print("Applied z shift: {} nm".format(args.zshift))


if args.ichk:
    with open(args.ichk, 'rb') as f:
        simulation.context.loadCheckpoint(f.read())

# Drude VirtualSites
simulation.context.computeVirtualSites()


print("\nInitial system energy")
print(simulation.context.getState(getEnergy=True).getPotentialEnergy())


# Energy minimization
if inputs.mini_nstep > 0:
    print("\nEnergy minimization: %s steps" % inputs.mini_nstep)
    simulation.minimizeEnergy(tolerance=inputs.mini_Tol*kilojoule/(nanometer*mole), maxIterations=inputs.mini_nstep)
    print(simulation.context.getState(getEnergy=True).getPotentialEnergy())

# Generate initial velocities
if inputs.gen_vel == 'yes':
    print("\nGenerate initial velocities")
    if inputs.gen_seed:
        simulation.context.setVelocitiesToTemperature(inputs.gen_temp, inputs.gen_seed)
    else:
        simulation.context.setVelocitiesToTemperature(inputs.gen_temp)

# Production
if inputs.nstep > 0:
    print("\nMD run: %s steps" % inputs.nstep)
    if inputs.nstdcd > 0:
        if not args.odcd: args.odcd = 'output.dcd'
        simulation.reporters.append(DCDReporter(args.odcd, inputs.nstdcd))
    simulation.reporters.append(
        StateDataReporter(sys.stdout, inputs.nstout, step=True, time=True, potentialEnergy=True, temperature=True, density=True, volume=True, progress=True,
                          remainingTime=True, speed=True, totalSteps=inputs.nstep, separator='\t')
    )
    pressure_file = open("pressure.dat", "w")
    pressure_file = open(args.opress, "w")
    simulation.reporters.append(
        PressureReporter(pressure_file, inputs.nstout, pressure_barostat)
    )

    simulation.step(inputs.nstep)
    pressure_file.close()




# Write restart file
if not (args.orst or args.ochk): args.orst = 'output.rst'
if args.orst:
    state = simulation.context.getState( getPositions=True, getVelocities=True )
    with open(args.orst, 'w') as f:
        f.write(XmlSerializer.serialize(state))
if args.ochk:
    with open(args.ochk, 'wb') as f:
        f.write(simulation.context.createCheckpoint())
if args.opdb:
    crd = simulation.context.getState(getPositions=True).getPositions()
    PDBFile.writeFile(psf.topology, crd, open(args.opdb, 'w'))


