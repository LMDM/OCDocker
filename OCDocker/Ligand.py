#!/usr/lib/python3

# Description
###############################################################################
'''
Sets of classes and functions that are used to process all content related to
the ligand.

They are imported as:

import OCDocker.Ligand as ocl
'''

# Imports
###############################################################################
from __future__ import annotations

import json
import os
import rdkit
import vaex

import vaex.dataframe as vdf

from openbabel import openbabel
from rdkit import Chem
from rdkit import RDLogger
from rdkit import DataStructs
from rdkit.Chem import AllChem
from rdkit.Chem import MACCSkeys
from rdkit.Chem import Descriptors
from rdkit.Chem import Descriptors3D
from rdkit.Chem.SaltRemover import SaltRemover
from rdkit.Chem.rdMolTransforms import ComputeCentroid
from threading import Lock
from typing import Any, Dict, List, Tuple, Union

from OCDocker.Initialise import *

import OCDocker.Toolbox.Conversion as occonversion
import OCDocker.Toolbox.FilesFolders as ocff
import OCDocker.Toolbox.Printing as ocprint
import OCDocker.Toolbox.Validation as ocvalidation

# Set output levels for openbabel
ob_log_handler = openbabel.OBMessageHandler()
ob_log_handler.SetOutputLevel(ocerror.Error.output_level)
if ocerror.Error.output_level == ocerror.ReportLevel.NONE:
    RDLogger.DisableLog('rdApp.*')

# License
###############################################################################
'''
OCDocker
Authors: Rossi, A.D.; Torres, P.H.M.;
[The Federal University of Rio de Janeiro]
Contact info:
Carlos Chagas Filho Institute of Biophysics
Laboratory for Molecular Modeling and Dynamics
Av. Carlos Chagas Filho 373 - CCS - bloco G1-19,
Cidade Universitária - Rio de Janeiro, RJ, CEP: 21941-902
E-mail address: arturossi10@gmail.com
This project is licensed under Creative Commons license (CC-BY-4.0) (Ver qual)
'''

# Classes
###############################################################################
class Ligand:
    """Load and compute ligand descriptors. You can provide either a molecule file
    (pdb/sdf/mol/mol2) or a rdkit.Chem.rdchem.Mol object. A name to indentify
    the molecule can be provided aswell."""

    # Declare the descriptors names as class attributes
    descriptors_names = {
        'AUTOCORR2D_': range(1, 193),
        'BCUT2D_': ["CHGHI", "CHGLO", "LOGPHI", "LOGPLOW", "MRHI", "MRLOW", "MWHI", "MWLOW"],
        'fr_': ["Al_COO", "Al_OH", "Al_OH_noTert", "ArN", "Ar_COO", "Ar_N", "Ar_NH", "Ar_OH", "COO", "COO2", "C_O", "C_O_noCOO", "C_S", "HOCCN", "Imine", "NH0", "NH1", "NH2", "N_O", "Ndealkylation1", "Ndealkylation2", "Nhpyrrole", "SH", "aldehyde", "alkyl_carbamate", "alkyl_halide", "allylic_oxid", "amide", "amidine", "aniline", "aryl_methyl", "azide", "azo", "barbitur", "benzene", "benzodiazepine", "bicyclic", "diazo", "dihydropyridine", "epoxide", "ester", "ether", "furan", "guanido", "halogen", "hdrzine", "hdrzone", "imidazole", "imide", "isocyan", "isothiocyan", "ketone", "ketone_Topliss", "lactam", "lactone", "methoxy", "morpholine", "nitrile", "nitro", "nitro_arom", "nitro_arom_nonortho", "nitroso", "oxazole", "oxime", "para_hydroxylation", "phenol", "phenol_noOrthoHbond", "phos_acid", "phos_ester", "piperdine", "piperzine", "priamide", "prisulfonamd", "pyridine", "quatN", "sulfide", "sulfonamd", "sulfone", "term_acetylene", "tetrazole", "thiazole", "thiocyan", "thiophene", "unbrch_alkane", "urea"],
        'AUTOCORR3D_': range(1, 81),
        'Chi': [str(j) + i if j < 2 else f"{j}{i}" for j in range(5) for i in ('', 'v', 'n') if not (j >= 2 and i == '')],
        'EState_VSA': range(1, 12),
        'FpDensityMorgan': range(1, 4),
        'Kappa': range(1, 4),
        'Mol': ["LogP", "MR", "Wt"],
        'Num': ["AliphaticCarbocycles", "AliphaticHeterocycles", "AliphaticRings", "AromaticCarbocycles", "AromaticHeterocycles", "AromaticRings", "HAcceptors", "HDonors", "Heteroatoms", "RadicalElectrons", "RotatableBonds", "SaturatedCarbocycles", "SaturatedHeterocycles", "SaturatedRings", "ValenceElectrons"],
        'NPR': range(1, 3),
        'PMI': range(1, 4),
        'PEOE_VSA': range(1, 15),
        'SMR_VSA': range(1, 11),
        'SlogP_VSA': range(1, 13),
        'VSA_EState': range(1, 11),
    }

    # Declare the single descriptors names as class attributes
    single_descriptors = [
        'BalabanJ', 'BertzCT', 'ExactMolWt', 'FractionCSP3', 'HallKierAlpha', 'HeavyAtomMolWt', 
        'HeavyAtomCount', 'Ipc', 'LabuteASA', 'TPSA', 'MaxAbsEStateIndex', 'MaxEStateIndex', 
        'MinAbsEStateIndex', 'MinEStateIndex', 'MaxAbsPartialCharge', 'MaxPartialCharge', 
        'MinAbsPartialCharge', 'MinPartialCharge', 'qed', 'RingCount', 'Asphericity', 'Eccentricity',
        'InertialShapeFactor', 'RadiusOfGyration', 'SpherocityIndex', 'NHOHCount', 'NOCount'
    ]

    # Create all the descriptors to be class attributes
    allDescriptors = [f'{desc_prefix}{i}' for desc_prefix, desc_indices in descriptors_names.items() for i in desc_indices] + single_descriptors

    def __init__(self, molecule: Union[str, rdkit.Chem.rdchem.Mol], name: str, sanitize: bool = True, from_json_descriptors: str = "") -> Union[int, None]: # type: ignore
        ''' Constructor for the Ligand class.
        
        Parameters
        ----------
        molecule : str | rdkit.Chem.rdchem.Mol
            The molecule to be processed. If a string is provided, it is assumed to be a path to a molecule file (pdb/sdf/mol/mol2). If a rdkit.Chem.rdchem.Mol object is provided, it is assumed to be a molecule object.
        name : str
            The name of the molecule.
        sanitize : bool
            If True, the molecule will be sanitized.
        from_json_descriptors : str
            If a path to a json file is provided, the descriptors will be read from the file instead of being computed.

        Returns
        -------
        int | None
            Returns None if the molecule was loaded successfully, otherwise an error code.
        '''

        # Set the path and structure (NEVER SHOUD BE NONE)
        self.path, self.molecule = loadMol(molecule, sanitize) # type: ignore
        # Set the boxPath (removing the file from the path)
        self.boxPath = os.path.join(os.path.dirname(self.path), "boxes/box0.pdb")
        
        # Define everything as None, except for the name
        if not "_split_" in name:
            self.name = name
        else:
            return ocerror.Error.invalid_molecule_name("The name of the ligand cannot contain the string '_split_'")

        # All attribute initializations
        for desc in Ligand.allDescriptors:
            setattr(self, desc, None)

        # If user pass a json
        if from_json_descriptors:
            # Read the descriptors from it
            data = read_descriptors_from_json(from_json_descriptors, return_data = True)
            # If data is None, a problem occurred while reading the json file
            if not data:
                ocprint.print_error(f"Problems while parsing json file: '{from_json_descriptors}'")
                return None
            
            #region assign
            self.name = data["Name"] # type: ignore

            # All attribute initializations
            for desc in Ligand.allDescriptors:
                setattr(self, desc, f'{data[desc]}') # type: ignore
            #endregion

        else:
            # Check if the name is empty
            if not name:
                ocprint.print_error("The Ligand name should not be empty!")
                return None
            self.name = name.replace(" ", "_")

            # Single attribute initializations
            for desc in Ligand.allDescriptors:
                # Check if the descriptor is AUTOCORR3D
                if not desc.startswith("AUTOCORR3D_"):
                    result = globals()[f'find{desc}'](self.molecule)
                    setattr(self, f'{desc}', result)

            #region 3D descriptors
            self._AUTOCORR3D = findAUTOCORR3D(self.molecule)

            # If AUTOCORR3D is not None
            if self._AUTOCORR3D:
                # Get the values from the list and assign them to the respective attributes 1 to 80
                for i in range(1, 81):
                    setattr(self, f'AUTOCORR3D_{i}', self._AUTOCORR3D[i-1])
            #endregion

    ## Private ##
    def __safe_to_dict(self) -> Dict[str, Union[int, float]]:
        '''Return all the properties (except the molecule object) for the Ligand object.

        Parameters
        ----------
        None
        
        Returns
        -------
        Dict[str, int | float]
            The properties of the Ligand object.
        '''

        # Create new dict
        properties = dict()

        # Set Name and Path
        properties["Name"] = self.name if self.name is not None else "-"
        properties["Path"] = self.path if self.path is not None else "-"

        # Combine both in one dict and return them
        return {**properties, **self.get_descriptors()}

    ## Public ##
    def print_attributes(self) -> None:
        '''Print the class attributes.

        Parameters
        ----------
        None

        Returns
        -------
        None
        '''

        #region prints
        
        # Initialize descriptors in each category
        # Calculate maximum length of descriptor names for both categories
        max_length = max(
            max(len(desc) for desc in Ligand.allDescriptors),
            len("Name"),
            len("Molecule")
        ) + 5

        print(f"{'Name'.ljust(max_length)}: '{self.name if self.name is not None else '-'}'")
        print(f"{'Molecule'.ljust(max_length)}: '{self.molecule if self.molecule is not None else '-'}'")

        # All attribute initializations
        for desc in Ligand.allDescriptors:
            attribute = getattr(self, desc)
            # Pad the attribute name to align
            print(f"{desc.ljust(max_length)}: '{attribute if attribute is not None else '-'}'")
        #endregion

        return None

    def get_descriptors(self) -> Dict[str, Union[int, float]]:
        '''Return the descriptors for the Ligand object.

        Parameters
        ----------
        None

        Returns
        -------
        Dict[str, Union[int, float]]
            A dictionary of the descriptors for the Ligand object.
        '''

        descriptors = {}

        # All attribute initializations
        for desc in Ligand.allDescriptors:
            attribute = getattr(self, desc)
            descriptors[desc] = attribute if attribute is not None else 0.0
        
        return descriptors # type: ignore

    def to_dict(self) -> Dict[str, Union[int, float, str]]:
        '''Return all the properties for the Ligand object.

        Parameters
        ----------
        None

        Returns
        -------
        Dict[str, Union[int, float, str]]
            A dictionary of all the properties for the Ligand object.
        '''

        # Create new dict
        properties = dict()
        # Set Name, Path and molecule
        properties["Name"] = self.name if self.name is not None else "-"
        properties["Path"] = self.path if self.path is not None else "-"
        properties["Molecule"] = self.molecule if self.molecule is not None else "-"
        # Combine both in one dict and return them
        return {**properties, **self.get_descriptors()}

    def to_json(self, overwrite: bool = False) -> int:
        '''Stores the descriptors as json to avoid the necessity of evaluate them many times.

        Parameters
        ----------
        overwrite : bool, optional
            If True, the json file will be overwritten, by default False.

        Returns
        -------
        int
            The exit code of the command (based on the Error.py code table).
        '''

        try:
            # Parameterize the path
            outputJson = f"{os.path.dirname(self.path)}/{self.name}_descriptors.json"
            # Check if the file exists
            if os.path.isfile(outputJson):
                # Check if the user wants to overwrite the file
                if not overwrite:
                    # If the file exists and overwrite is False, return the file exists error
                    return ocerror.Error.file_exists(f"The file {outputJson} already exists and the overwrite flag is set to False, no file will be generated or overwrited.", ocerror.ReportLevel.WARNING)
                # Warns the user that the file will be overwritten
                _ = ocerror.Error.file_exists(f"The file '{outputJson}' already exists. It will be OVERWRITED!!!")

            try:
                # Create a lock for multithreading
                lock = Lock()
                with lock:
                    # Open the file for writing
                    with open(outputJson, 'w') as outfile:
                        # Write the json file
                        json.dump(self.__safe_to_dict(), outfile)
                return ocerror.Error.ok()
            except Exception as e:
                return ocerror.Error.write_file(f"Problems while writing the file '{outputJson}' Error: {e}.")
        except Exception as e:
            return ocerror.Error.unknown(f"Unknown error while converting the ligand {self.name} to json.\nError: {e}", ocerror.ReportLevel.WARNING)

    def is_valid(self) -> bool:
        '''Check if a Ligand object is valid.

        Parameters
        ----------
        None

        Returns
        -------
        bool
            True if the Ligand object is valid, False otherwise.
        '''

        print([getattr(self, attr) for attr in Ligand.allDescriptors])

        #region if any attribute is None (will check for every attribute in the ligand object)
        if any(getattr(self, attr) is None for attr in Ligand.allDescriptors):
            return False
        #endregion

        return True

    def to_smiles(self) -> Union[str, int]:
        '''Return the smiles of the molecule.

        Parameters
        ----------
        None

        Returns
        -------
        str | int
            The smiles of the molecule, if fails the exit code of the command (based on the Error.py code table).
        '''

        return get_smiles(self.molecule)

    def is_same_molecule(self, molecule: Union[rdkit.Chem.rdchem.Mol, Ligand], sanitize: bool = True) -> Union[bool, int]: # type: ignore
        '''Compare two molecules to check if they are the same using their MACCSkeys.

        Parameters
        ----------
        molecule : rdkit.Chem.rdchem.Mol | ocl.Ligand
            The molecule to compare with.
        sanitize : bool, optional
            Flag to allow, or not, molecules sanitization. (default is True)

        Returns
        -------
        bool | int
            If both molecules are the same, return True. If both molecules are not the same, return False. If fails, return an error code.
        '''

        # Get the MACCSKeys for the ligand object
        ligandMACCSSKeys = MACCSkeys.GenMACCSKeys(self.molecule)
        # Check if the type of the molecule is a Ligand
        if type(molecule) == Ligand:
            # If yes, get its MACCSKeys
            targetMACCSSKeys = MACCSkeys.GenMACCSKeys(molecule)
        # Otherwise check if it is a Chem.rdchem.Mol object
        elif type(molecule) == Chem.rdchem.Mol:
            # If it is, get its smiles using the Ligand public function, get_smiles()
            mol = loadMol(molecule, sanitize = sanitize)
            targetMACCSSKeys = MACCSkeys.GenMACCSKeys(molecule)
        # If is neither both types above
        else:
            # Return an error
            return ocerror.Error.wrong_type(f"The provided variable is a '{type(molecule)}' and was expected a 'rdkit.Chem.rdchem.Mol' or 'ocl.Ligand'.")
        # Check if the Fingerprints are the same using the Tanimoto similarity
        if DataStructs.FingerprintSimilarity(ligandMACCSSKeys, targetMACCSSKeys) == 1.0:
            # If they are the same, return True
            return True
        # Otherwise (they are not the same)
        else:
            # Return False
            return False

    def is_same_molecule_SMILES(self, molecule: Union[rdkit.Chem.rdchem.Mol, Ligand], sanitize: bool = True) -> Union[bool, int]: # type: ignore
        '''Compare two molecules to check if they are the same using their SMILES and FpDensityMorgan 1 2 and 3.

        Parameters
        ----------
        molecule : rdkit.Chem.rdchem.Mol | ocl.Ligand
            The molecule to compare with.
        sanitize : bool, optional
            Flag to allow, or not, molecules sanitization. (default is True)

        Returns
        -------
        bool | int
            If both molecules are the same, return True. If both molecules are not the same, return False. If fails, return an error code.
        '''

        # Get the smiles for the ligand object
        molSmiles = self.to_smiles()
        # Check if the type of the molecule is a Ligand
        if type(molecule) == Ligand:
            # If yes, use the to_smiles Ligand method
            targetMolSmiles = molecule.to_smiles()
            targetMolMorganFp1 = molecule.FpDensityMorgan1 # type: ignore
            targetMolMorganFp2 = molecule.FpDensityMorgan2 # type: ignore
            targetMolMorganFp3 = molecule.FpDensityMorgan3 # type: ignore

        # Otherwise check if it is a Chem.rdchem.Mol object
        elif type(molecule) == Chem.rdchem.Mol:
            # If it is, get its smiles using the Ligand public function, get_smiles()
            mol = loadMol(molecule, sanitize = sanitize)
            targetMolSmiles = get_smiles(mol)
            targetMolMorganFp1 = findFpDensityMorgan1(mol)
            targetMolMorganFp2 = findFpDensityMorgan2(mol)
            targetMolMorganFp3 = findFpDensityMorgan3(mol)

        # If is neither both types above
        else:
            # Return an error
            return ocerror.Error.wrong_type(f"The provided variable is a '{type(molecule)}' and was expected a 'rdkit.Chem.rdchem.Mol' or 'ocl.Ligand'.")
        # Check if both smiles and MorganFp 1, 2 and 3 are the same
        if molSmiles == targetMolSmiles and  self.FpDensityMorgan1 == targetMolMorganFp1 and self.FpDensityMorgan2 == targetMolMorganFp2 and self.FpDensityMorgan3 == targetMolMorganFp3: # type: ignore
            # If they are the same, return True
            return True
        # Otherwise (they are not the same)
        else:
            # Return False
            return False

    def get_centroid(self, sanitize: bool = True) -> rdkit.Geometry.rdGeometry.Point3D: # type: ignore
        '''Get the centroid of the molecule.

        Parameters
        ----------
        sanitize : bool, optional
            Flag to allow, or not, molecules sanitization. (default is True)

        Returns
        -------
        rdkit.Geometry.rdGeometry.Point3D
            The centroid of the molecule.
        '''

        # Compute the centroid of the molecule and return it
        return get_centroid(self.molecule, sanitize = sanitize)

    def create_box(self, centroid: Union[Tuple[float, float, float], None] = None, savePath: str = "", boxLength: float = 2.9, overwrite: bool = False) -> Union[int, None]:
        '''Create a box file to be used by docking software.

        Parameters
        ----------
        centroid : tuple | None, optional
            The centroid of the box. If not provided, the centroid of the molecule will be used. (default is None)
        savePath : str, optional
            The path to save the box file. If not provided, the box file will be saved in the same path as the molecule. (default is "", which turns into self.boxPath)
        boxLength : float, optional
            The length of the box. (default is 2.9)
        overwrite : bool, optional
            Flag to allow, or not, the overwrite of the box file. (default is False)

        Returns
        -------
        int | None
            If the box file was created, return None. If fails, return the exit code of the command (based on the Error.py code table).
        '''

        # Check if the box file already exists
        if os.path.isfile(savePath) and not overwrite:
            # If it exists and the overwrite flag is False, return an error
            return ocerror.Error.file_exists(f"The box file '{savePath}' already exists. If you want to overwrite it, set the 'overwrite' flag to True.")
            
        # If the centroid is not defined
        if not centroid:
            # Compute it
            centroid = self.get_centroid()

        # Check if the centroid is the type rdkit.Geometry.rdGeometry.Point3D
        if type(centroid) == rdkit.Geometry.rdGeometry.Point3D: # type: ignore
            centroid = (centroid.x, centroid.y, centroid.z) # type: ignore

        # Get the partial size for each axis (to determine how much should be expanded in each direction)
        partialSize = (boxLength * self.RadiusOfGyration) / 2 # type: ignore

        # Create the box using this Centroid
        box = {
            "min_x": centroid[0] - partialSize, # type: ignore
            "max_x": centroid[0] + partialSize, # type: ignore
            "min_y": centroid[1] - partialSize, # type: ignore
            "max_y": centroid[1] + partialSize, # type: ignore
            "min_z": centroid[2] - partialSize, # type: ignore
            "max_z": centroid[2] + partialSize  # type: ignore
        }

        # Get dimensions for each axis and its center (round to 3 decimals)
        dim_x = abs(round(box["max_x"] - box["min_x"], 3))
        dim_y = abs(round(box["max_y"] - box["min_y"], 3))
        dim_z = abs(round(box["max_z"] - box["min_z"], 3))

        # Get the size of the center (starting from the origin) (not using dim because I want to round only once)
        center_x = abs((box["max_x"] - box["min_x"])/2)
        center_y = abs((box["max_y"] - box["min_y"])/2)
        center_z = abs((box["max_z"] - box["min_z"])/2)
        # Since the boxes might not have one corner at the origin, shift it in all directions X,Y,Z
        center_x = round(center_x + box["min_x"], 3)
        center_y = round(center_y + box["min_y"], 3)
        center_z = round(center_z + box["min_z"], 3)

        # Convert the values found above to string with 8 chars (complete with spaces to the left) as the .pdb file model
        min_x = " " * (8 - len(str(round(box["min_x"], 3)))) + str(round(box["min_x"], 3))
        max_x = " " * (8 - len(str(round(box["max_x"], 3)))) + str(round(box["max_x"], 3))
        min_y = " " * (8 - len(str(round(box["min_y"], 3)))) + str(round(box["min_y"], 3))
        max_y = " " * (8 - len(str(round(box["max_y"], 3)))) + str(round(box["max_y"], 3))
        min_z = " " * (8 - len(str(round(box["min_z"], 3)))) + str(round(box["min_z"], 3))
        max_z = " " * (8 - len(str(round(box["max_z"], 3)))) + str(round(box["max_z"], 3))

        dim_x = " " * (8 - len(str(round(dim_x, 3)))) + str(round(dim_x, 3))
        dim_y = " " * (8 - len(str(round(dim_y, 3)))) + str(round(dim_y, 3))
        dim_z = " " * (8 - len(str(round(dim_z, 3)))) + str(round(dim_z, 3))

        center_x = " " * (8 - len(str(round(center_x, 3)))) + str(round(center_x, 3))
        center_y = " " * (8 - len(str(round(center_y, 3)))) + str(round(center_y, 3))
        center_z = " " * (8 - len(str(round(center_z, 3)))) + str(round(center_z, 3))

        # If the savePath is not defined
        if not savePath:
            # Set it as the same dir as the ligand
            savePath = os.path.join(os.path.split(self.path)[0], 'boxes')
            # If the savePath does not exist
            if not os.path.exists(savePath):
                # Create it
                _ = ocff.safe_create_dir(savePath)
        else:
            # If the savePath does not exist, warn the user
            if not os.path.exists(savePath):
                _ =  ocerror.Error.dir_does_not_exist(f"The savePath '{savePath}' does not exist. Creating it.", level = ocerror.ReportLevel.WARNING)
                os.mkdir(savePath)

        # Write out the box file (following the one given in the DUD-E database)
        with open(f"{savePath}/box0.pdb", 'w') as f:
            f.write(f"HEADER    CORNERS OF BOX      {min_x}{min_y}{min_z}{max_x}{max_y}{max_z}\n")
            f.write(f"REMARK    CENTER (X Y Z)      {center_x}{center_y}{center_z}\n")
            f.write(f"REMARK    DIMENSIONS (X Y Z)  {dim_x}{dim_y}{dim_z}\n")
            f.write(f"ATOM      1  DUA BOX     1    {min_x}{min_y}{min_z}\n")
            f.write(f"ATOM      2  DUB BOX     1    {max_x}{min_y}{min_z}\n")
            f.write(f"ATOM      3  DUC BOX     1    {max_x}{min_y}{max_z}\n")
            f.write(f"ATOM      4  DUD BOX     1    {min_x}{min_y}{max_z}\n")
            f.write(f"ATOM      5  DUE BOX     1    {min_x}{max_y}{min_z}\n")
            f.write(f"ATOM      6  DUF BOX     1    {max_x}{max_y}{min_z}\n")
            f.write(f"ATOM      7  DUG BOX     1    {max_x}{max_y}{max_z}\n")
            f.write(f"ATOM      8  DUH BOX     1    {min_x}{max_y}{max_z}\n")
            f.write("CONECT    1    2    4    5\n")
            f.write("CONECT    2    1    3    6\n")
            f.write("CONECT    3    2    4    7\n")
            f.write("CONECT    4    1    3    8\n")
            f.write("CONECT    5    1    6    8\n")
            f.write("CONECT    6    2    5    7\n")
            f.write("CONECT    7    3    6    8\n")
            f.write("CONECT    8    4    5    7\n")
        
        return None

# Functions
###############################################################################
## Private ##

## Public ##
def splitMolecules(molecule: str, outputDir: str = "", prefix: str = "ligand") -> List[str]:
    '''Given a molecule file, checks if it has more than one ligand, if positive, splits the file into multiple single molecule files. Uses openbabel python library. TODO: Make this function work better with the new database structure.

    Parameters
    ----------
    molecule : str
        The path to the molecule file.
    outputDir : str, optional
        The path to the output directory, by default ""
    Input:
      molecule  [string]                   - Path to the molecule.
      outputDir [string] DEFAULT: ""       - The output directory. If it is empty the outputDir will be the input dir plus an extra dir called ligand.
      prefix    [string] DEFAULT: "ligand" - The output prefix for ligand file name.
    Return:
      [list(string)] - A list of paths to the new files.
    '''

    # Initialise an empty list to hold all files paths
    ligand_files = []
    # Grab the extension and path
    extension = ocvalidation.validate_obabel_extension(molecule)

    # If the outputDir is not defined
    if not outputDir:
        # Set it as the same dir as the ligand
        outputDir = f"{os.path.split(os.path.abspath(molecule))[0]}/compounds"

    # Check if the extension is valid
    if type(extension) != str:
        ocprint.print_error(f"Problems while reading the ligand file '{molecule}'.")
    else:
        # Create the conversion object
        obConversion = openbabel.OBConversion()
        # Set the input/output format
        obConversion.SetInAndOutFormats(extension, "mol2")
        # Create the OBMol object
        mol = openbabel.OBMol()
        # Read the first molecule
        molecules = obConversion.ReadFile(mol, molecule)
        # Counter for files
        molNum = 1
        # For each molecule in the file
        while molecules:
            out_path = f"{outputDir}/{prefix}_{molNum}.mol2"
            # Write the mol object to the output performing the conversion
            obConversion.WriteFile(mol, out_path)
            # Recreate mol object
            mol = openbabel.OBMol()
            # Read it again
            molecules = obConversion.Read(mol)
            # Increase the counter
            molNum += 1
            # Add the path to the ligand_files list
            ligand_files.append(out_path)

    return ligand_files

def multipleMoleculesSDF(molecule: rdkit.Chem.rdchem.Mol) -> List[Ligand]: # type: ignore
    '''Parse a .sdf or .mol2 file with multiple molecules returning a list of ligands.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule object.

    Returns
    -------
    List[Ligand]
        A list of ligands.
    '''

    # List to hold multiple Ligand objects
    ligands = []
    # Check if the path is a string (it is assumed that the provided path is already a sdf)
    if type(molecule) == str:
        # Check if file exists
        if os.path.isfile(molecule):
            # Check if the extension of the file is .sdf
            extension = os.path.splitext(molecule)[1]
            if extension in [".sdf", ".mol2"]:
                # Split the mol file
                molsPaths = splitMolecules(molecule)
                # For each molecule
                for molPath in molsPaths:
                    # Get molecule name
                    name = os.path.splitext(os.path.basename(molecule))[0]
                    # Append to the list
                    ligands.append(Ligand(molPath, name=name))
            else:
                # This case the return code is suppressed because it is needed to return None in case of failure
                _ = ocerror.Error.wrong_type(message=f"The molecule file MUST be the .sdf format!", level=ocerror.ReportLevel.WARNING)
        else:
            # File does not exist
            _ = ocerror.Error.file_do_not_exist(message=f"The file '{molecule}' does not exist!", level=ocerror.ReportLevel.WARNING)
    else:
        # This case the return code is suppressed because it is needed to return None in case of failure
        _ = ocerror.Error.wrong_type(message=f"The molecule file path MUST be a string!", level=ocerror.ReportLevel.WARNING)

    return ligands

def loadMol(molecule: Union[str, Chem.rdchem.Mol], sanitize: bool = True) -> Tuple[str, Union[Chem.rdchem.Mol, None]]:
    ''' Load a molecule pdb/sdf/mol/mol2 if a path is provided or just assign the Mol object to the molecule.

    Parameters
    ----------
    molecule : str/rdkit.Chem.rdchem.Mol
        The molecule path or the Mol object.

    Returns
    -------
    Tuple[str, Chem.rdchem.Mol | None]
        The molecule object and the path to the molecule.
    '''

    # Check if the type of the variable molecule is a string or a rdkit.Chem.rdchem.Mol
    if isinstance(molecule, Chem.rdchem.Mol):
        # Since is already a molecule, assign it to the class
        return "", molecule

    if isinstance(molecule, str):
        # Check if file exists
        if not os.path.isfile(molecule):
            # File does not exist
            _ = ocerror.Error.file_do_not_exist(message=f"The file '{molecule}' does not exist!", level = ocerror.ReportLevel.WARNING)
            return "", None

        # Determine the extension and use appropriate RDKit functions
        extension = os.path.splitext(molecule)[1].lower()
        supported_extensions = ['.pdb', '.sdf', '.mol', '.mol2', '.smi', '.smiles']

        # The file extension is not supported, print data
        if extension not in supported_extensions:
            # This case the return code is suppressed because it is needed to return None in case of failure
            _ = ocerror.Error.unsupported_extension(message=f"The ligand {molecule} has a unsupported extension.\nCurrently the supported extensions are {', '.join(supported_extensions)}.", level = ocerror.ReportLevel.WARNING)
            return "", None

        # Function map for file extension to RDKit loading function
        load_functions = {
            ".pdb": Chem.rdmolfiles.MolFromPDBFile, # type: ignore
            ".sdf": Chem.rdmolfiles.SDMolSupplier, # type: ignore
            ".mol": Chem.rdmolfiles.MolFromMolFile, # type: ignore
            ".mol2": Chem.rdmolfiles.MolFromMol2File, # type: ignore
        }

        # Load the molecule with appropriate loader
        if extension in load_functions:
            # Get the function to load the molecule
            load_func = load_functions[extension]
            # Load the molecule
            mol = load_func(molecule, sanitize = sanitize)
        elif extension in ['.smi', '.smiles']:
            # Read the smiles file into a string
            with open(molecule, 'r') as file:
                smiles = file.read().strip()
            # Load the molecule
            mol = Chem.MolFromSmiles(smiles, sanitize = sanitize) # type: ignore
            # If the molecule was loaded
            if mol:
                # Find its name (without extension)
                name = os.path.splitext(os.path.basename(molecule))[0]
                # Set its name
                mol.SetProp("_Name", name)
                # Remove the salts
                mol = SaltRemover().StripMol(mol)
                # Add the hydrogens
                mol = Chem.AddHs(mol) # type: ignore
                # Embed the molecule
                AllChem.EmbedMolecule(mol, AllChem.ETKDG()) # type: ignore
                # Optimize the molecule
                AllChem.UFFOptimizeMolecule(mol) # type: ignore
            else:
                # The molecule could not be loaded
                _ = ocerror.Error.parse_molecule(f"The molecule '{molecule}' could not be parsed from smiles.", level = ocerror.ReportLevel.WARNING)
                return "", None

        # Handling of multiple molecules in a .sdf file
        if isinstance(mol, rdmolfiles.SDMolSupplier): # type: ignore
            mol_list = list(mol) # type: ignore
            if len(mol_list) > 1:
                print("Warning: The .sdf file contains more than one molecule. Only the first will be processed.")
            mol = mol_list[0] if mol_list else None

        # Check if the molecule was loaded
        if mol is None: # type: ignore
            _ = ocerror.Error.parse_molecule(f"The molecule '{molecule}' could not be parsed.", level = ocerror.ReportLevel.WARNING)
            return "", None

        # If sanitize is off
        if not sanitize:
            # Turn off the property cache
            mol.UpdatePropertyCache(strict=False) # type: ignore
            # Perform a partial sanitization (THIS IS VERY IMPORTANT!!!!)
            Chem.SanitizeMol( # type: ignore
                mol, # type: ignore
                Chem.SANITIZE_FINDRADICALS | # type: ignore
                Chem.SANITIZE_KEKULIZE | # type: ignore
                Chem.SANITIZE_SETAROMATICITY | # type: ignore
                Chem.SANITIZE_SETCONJUGATION | # type: ignore
                Chem.SANITIZE_SETHYBRIDIZATION | # type: ignore
                Chem.SANITIZE_SYMMRINGS, # type: ignore
                catchErrors=True
            )
        
        # If the molecule is not in mol2 format
        if extension != ".mol2":
            # Since is needed to convert the ligand, create the output path
            outputMoleculePath = f"{os.path.dirname(molecule)}/ligand.mol2"
            
            # Check if it is not a smiles file
            if extension not in [".smi", ".smiles"]:
                # Convert the molecule
                occonversion.convertMols(molecule, outputMoleculePath)
            else:
                # Convert the molecule
                occonversion.convertMolsFromString("", outputMoleculePath, mol = mol) # type: ignore
            
            # Return the molecule
            return outputMoleculePath, mol # type: ignore

        # Return the molecule
        return molecule, mol # type: ignore

    # The variable is not in a supported data format
    _ = ocerror.Error.unsupported_extension(message=f"Unsupported molecule data. Please support either a molecule path (string) or a rdkit.Chem.rdchem.Mol object.", level=ocerror.ReportLevel.WARNING)

    return "", None

def read_descriptors_from_json(path: str, return_data: bool = False, return_vaex: bool = False) -> Union[Dict[str, Union[str, float, int]], Tuple[Union[str, float, int]], vdf.DataFrameLocal, None]:
    ''' Read the descriptors from a JSON file.

    Parameters
    ----------
    path : str
        The path to the JSON file.
    return_data : bool, optional
        If True, returns a dictionary with the descriptors. It only works when return_vaex is False. Default is False.
    return_vaex : bool, optional
        If True, returns a vaex DataFrame with the descriptors. Will also behave like when return_data is True. Default is False.
    
    Returns
    -------
    Dict[str, str | float | int]] | Tuple[str | float | int]] | vdf.DataFrameLocal | None
        The descriptors or None if an error occurs.
    
    Raises
    ------
    KeyError
        If the expected keys are not found in the JSON file.
    '''
    try:
        with open(path, 'r') as f:
            data = json.load(f)
        
        # Construct the list of expected keys
        keys = ["Name"] + Ligand.allDescriptors

        # Check for missing keys
        missing_keys = [key for key in keys if key not in data]
        if missing_keys:
            raise KeyError(f"Missing keys in JSON file '{path}': {', '.join(missing_keys)}")

        if return_vaex or return_data:
            # Rename 'Name' to 'Ligand' and remove 'Path' if they exist
            if 'Name' in data:
                data['Ligand'] = data.pop('Name')
            data.pop('Path', None)  # Remove 'Path' if it exists

            if return_vaex:
                data = { key: [value] for key, value in data.items() }  # Convert values to lists
                return vaex.from_dict(data)

            return data

        # If not returning as data or vaex, return tuple of values
        return tuple(data[key] for key in keys) # type: ignore

    except KeyError as e:
        print(f"Error: {e}")  # Replace with your logging mechanism
    except Exception as e:
        print(f"Could not read the file '{path}'. Error: {e}")  # Replace with your logging mechanism

    return None

def get_smiles(molecule: rdkit.Chem.rdchem.Mol) -> Union[str, int]: # type: ignore
    '''Return the smiles of the molecule

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to get the smiles from.

    Returns
    -------
    str | int
        The smiles of the molecule or the error code or the exit code of the command (based on the Error.py code table).
    '''

    if molecule:
        if type(molecule) == rdkit.Chem.rdchem.Mol: # type: ignore
            return Chem.MolToSmiles(molecule) # type: ignore
        return ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")

    return ocerror.Error.not_set(f"The variable is not set.")

def get_centroid(molecule: Union[str, rdkit.Chem.rdchem.Mol], sanitize = True) -> rdkit.Geometry.rdGeometry.Point3D: # type: ignore
    '''Get the centroid of the molecule.

    Parameters
    ----------
    molecule : str | rdkit.Chem.rdchem.Mol
        The molecule to get the centroid or its path.
    sanitize : bool, optional
        If the molecule should be sanitized, by default True.

    Returns
    -------
    rdkit.Geometry.rdGeometry.Point3D
        The centroid of the molecule.
    '''

    # Check if the molecule is a string (means that it is a path)
    if type(molecule) == str:
        # Load it
        _, molecule = loadMol(molecule, sanitize = sanitize)

    # Get the molecule conformer
    conf = molecule.GetConformer() # type: ignore

    # Compute the centroid of the molecule and return it
    return ComputeCentroid(conf)


# Descriptors functions #

#region AUTOCORR descriptors
def findAUTOCORR2D_1(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_1 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_1 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_1(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")
    
    return None

def findAUTOCORR2D_2(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_2 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_2 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_2(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_3(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_3 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_3 value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_3(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_4(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_4 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_4 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_4(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_5(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_5 descriptor.
        
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_5 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_5(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_6(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_6 descriptor.
        
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_6 value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_6(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_7(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_7 descriptor.
        
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_7 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_7(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_8(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_8 descriptor.
        
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_8 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_8(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_9(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_9 descriptor.
        
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_9 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_9(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_10(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_10 descriptor.
        
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_10 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_10(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_11(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_11 descriptor.
        
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_11 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_11(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_12(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_12 descriptor.
        
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_12 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_12(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_13(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_13 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_13 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_13(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")


    return None

def findAUTOCORR2D_14(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_14 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_14 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_14(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_15(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_15 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_15 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_15(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_16(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_16 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_16 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_16(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_17(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_17 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_17 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_17(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_18(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_18 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_18 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_18(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")
    
    return None

def findAUTOCORR2D_19(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_19 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_19 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_19(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_20(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_20 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_20 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_20(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_21(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_21 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_21 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_21(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_22(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_22 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_22 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_22(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_23(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_23 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_23 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_23(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_24(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_24 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_24 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_24(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_25(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_25 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_25 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_25(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_26(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_26 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_26 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_26(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_27(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_27 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_27 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_27(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_28(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_28 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_28 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_28(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_29(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_29 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_29 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_29(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_30(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_30 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_30 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_30(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_31(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_31 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_31 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_31(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_32(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_32 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_32 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_32(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_33(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_33 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_33 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_33(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_34(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_34 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_34 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_34(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_35(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_35 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_35 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_35(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_36(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_36 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_36 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_36(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_37(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_37 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_37 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_37(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_38(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_38 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_38 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_38(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_39(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_39 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_39 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_39(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_40(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_40 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_40 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_40(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_41(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_41 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_41 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_41(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_42(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_42 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_42 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_42(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_43(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_43 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_43 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_43(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_44(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_44 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_44 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_44(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_45(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_45 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_45 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_45(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_46(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_46 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_46 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_46(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_47(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_47 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_47 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_47(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_48(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_48 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_48 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_48(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_49(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_49 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_49 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_49(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_50(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_50 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_50 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_50(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_51(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_51 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_51 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_51(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_52(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_52 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_52 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_52(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_53(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_53 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_53 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_53(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_54(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_54 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_54 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_54(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_55(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_55 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_55 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_55(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_56(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_56 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_56 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_56(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_57(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_57 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_57 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_57(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_58(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_58 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_58 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_58(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_59(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_59 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_59 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_59(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_60(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_60 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_60 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_60(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_61(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_61 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_61 value or None if parsing the descriptor fails.
    '''
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_61(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_62(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_62 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_62 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_62(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_63(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_63 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_63 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_63(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_64(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_64 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_64 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_64(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_65(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_65 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_65 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_65(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_66(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_66 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_66 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_66(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_67(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_67 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_67 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_67(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_68(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_68 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_68 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_68(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_69(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_69 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_69 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_69(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_70(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_70 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_70 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_70(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_71(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_71 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_71 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_71(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_72(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_72 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_72 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_72(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_73(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_73 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_73 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_73(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_74(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_74 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_74 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_74(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_75(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_75 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_75 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_75(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_76(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_76 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_76 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_76(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_77(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_77 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_77 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_77(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_78(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_78 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_78 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_78(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_79(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_79 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_79 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_79(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_80(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_80 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_80 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_80(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_81(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_81 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_81 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_81(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_82(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_82 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_82 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_82(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_83(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_83 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_83 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_83(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_84(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_84 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_84 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_84(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_85(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_85 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_85 value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_85(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_86(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_86 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_86 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_86(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_87(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_87 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_87 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_87(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_88(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_88 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_88 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_88(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_89(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_89 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_89 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_89(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_90(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_90 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_90 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_90(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_91(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_91 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_91 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_91(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_92(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_92 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_92 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_92(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_93(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_93 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_93 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_93(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_94(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_94 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_94 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_94(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_95(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_95 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_95 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_95(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_96(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_96 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_96 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_96(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_97(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_97 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_97 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_97(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_98(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_98 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_98 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_98(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_99(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_99 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_99 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_99(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_100(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_100 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_100 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_100(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_101(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_101 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_101 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_101(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_102(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_102 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_102 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_102(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_103(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_103 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_103 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_103(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_104(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_104 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_104 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_104(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_105(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_105 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_105 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_105(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_106(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_106 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_106 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_106(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_107(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_107 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_107 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_107(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_108(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_108 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_108 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_108(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_109(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_109 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_109 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_109(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_110(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_110 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_110 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_110(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_111(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_111 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_111 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_111(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_112(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_112 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_112 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_112(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_113(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_113 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_113 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_113(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_114(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_114 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_114 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_114(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_115(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_115 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_115 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_115(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_116(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_116 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_116 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_116(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_117(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_117 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_117 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_117(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_118(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_118 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_118 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_118(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_119(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_119 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_119 value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_119(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_120(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_120 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_120 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_120(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_121(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_121 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_121 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_121(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_122(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_122 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_122 value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_122(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_123(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_123 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_123 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_123(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_124(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_124 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_124 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_124(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_125(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_125 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_125 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_125(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_126(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_126 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_126 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_126(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_127(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_127 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_127 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_127(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_128(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_128 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_128 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_128(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_129(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_129 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_129 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_129(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_130(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_130 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_130 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_130(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_131(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_131 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_131 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_131(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_132(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_132 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_132 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_132(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_133(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_133 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_133 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_133(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_134(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_134 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_134 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_134(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_135(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_135 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_135 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_135(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_136(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_136 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_136 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_136(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_137(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_137 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_137 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_137(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_138(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_138 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_138 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_138(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_139(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_139 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_139 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_139(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_140(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_140 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_140 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_140(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_141(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_141 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_141 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_141(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_142(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_142 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_142 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_142(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_143(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_143 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_143 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_143(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_144(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_144 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_144 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_144(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_145(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_145 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_145 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_145(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_146(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_146 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_146 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_146(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_147(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_147 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_147 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_147(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_148(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_148 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_148 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_148(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_149(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_149 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_149 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_149(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_150(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_150 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_150 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_150(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_151(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_151 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_151 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_151(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_152(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_152 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_152 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_152(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_153(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_153 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_153 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_153(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_154(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_154 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_154 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_154(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_155(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_155 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_155 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_155(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_156(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_156 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_156 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_156(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_157(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_157 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_157 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_157(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_158(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_158 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_158 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_158(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_159(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_159 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_159 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_159(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_160(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_160 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_160 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_160(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_161(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_161 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_161 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_161(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_162(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_162 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_162 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_162(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_163(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_163 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_163 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_163(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_164(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_164 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_164 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_164(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_165(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_165 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_165 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_165(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_166(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_166 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_166 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_166(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_167(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_167 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_167 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_167(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_168(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_168 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_168 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_168(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_169(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_169 descriptor.
    
    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_169 value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_169(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_170(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_170 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_170 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_170(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_171(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_171 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_171 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_171(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_172(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_172 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_172 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_172(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_173(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_173 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_173 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_173(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_174(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_174 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_174 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_174(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_175(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_175 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_175 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_175(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_176(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_176 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_176 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_176(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_177(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_177 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_177 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_177(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_178(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_178 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_178 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_178(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_179(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_179 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_179 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_179(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_180(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_180 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_180 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_180(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_181(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_181 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_181 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_181(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_182(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_182 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_182 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_182(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_183(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_183 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_183 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_183(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_184(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_184 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_184 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_184(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_185(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_185 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_185 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_185(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_186(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_186 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_186 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_186(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_187(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_187 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_187 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_187(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_188(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_188 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_188 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_188(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_189(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_189 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_189 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_189(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_190(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_190 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_190 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_190(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_191(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_191 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_191 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_191(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAUTOCORR2D_192(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the autocorrelation2D_192 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The autocorrelation2D_192 value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.AUTOCORR2D_192(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

#endregion

#region BCUT2D descriptors
def findBCUT2D_CHGHI(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the BCUT2D_CHGHI descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The BCUT2D_CHGHI value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.BCUT2D_CHGHI(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findBCUT2D_CHGLO(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the BCUT2D_CHGLO descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The BCUT2D_CHGLO value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.BCUT2D_CHGLO(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findBCUT2D_LOGPHI(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the BCUT2D_LOGPHI descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The BCUT2D_LOGPHI value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.BCUT2D_LOGPHI(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findBCUT2D_LOGPLOW(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the BCUT2D_LOGPLOW descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The BCUT2D_LOGPLOW value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.BCUT2D_LOGPLOW(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findBCUT2D_MRHI(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''
    Compute the BCUT2D_MRHI descriptor.
    Input:
      molecule [rdkit.Chem.rdchem.Mol] - The molecule to be evaluated.
    Return:
      [float] - The BCUT2D_MRHI descriptor.
      [None]   - If parsing the descriptor fails.
    '''
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.BCUT2D_MRHI(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findBCUT2D_MRLOW(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the BCUT2D_MRLOW descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The BCUT2D_MRLOW value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.BCUT2D_MRLOW(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findBCUT2D_MWHI(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the BCUT2D_MWHI descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The BCUT2D_MWHI value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.BCUT2D_MWHI(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findBCUT2D_MWLOW(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the BCUT2D_MWLOW descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The BCUT2D_MWLOW value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.BCUT2D_MWLOW(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

#endregion

def findBalabanJ(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the BalabanJ descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The BalabanJ value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.BalabanJ(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findBertzCT(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the BertzCT descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The BertzCT value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.BertzCT(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

#region Chi descriptors
def findChi0(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the Chi0 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The Chi0 value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.Chi0(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findChi0n(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the Chi0n descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The Chi0n value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.Chi0n(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findChi0v(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the Chi0v descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The Chi0v value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.Chi0v(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findChi1(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the Chi1 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The Chi1 value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.Chi1(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findChi1n(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the Chi1n descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The Chi1n value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.Chi1n(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findChi1v(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the Chi1v descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The Chi1v value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.Chi1v(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findChi2n(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the Chi2n descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The Chi2n value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.Chi2n(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findChi2v(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the Chi2v descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The Chi2v value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.Chi2v(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findChi3n(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the Chi3n descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The Chi3n value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.Chi3n(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findChi3v(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the Chi3v descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The Chi3v value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.Chi3v(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findChi4n(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the Chi4n descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The Chi4n value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.Chi4n(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findChi4v(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the Chi4v descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The Chi4v value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.Chi4v(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

#endregion

#region EState descriptors
def findEState_VSA1(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the EState_VSA1 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The EState_VSA1 value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.EState_VSA1(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findEState_VSA2(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the EState_VSA2 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The EState_VSA2 value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.EState_VSA2(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findEState_VSA3(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the EState_VSA3 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The EState_VSA3 value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.EState_VSA3(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findEState_VSA4(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the EState_VSA4 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The EState_VSA4 value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.EState_VSA4(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findEState_VSA5(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the EState_VSA5 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The EState_VSA5 value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.EState_VSA5(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findEState_VSA6(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the EState_VSA6 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The EState_VSA6 value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.EState_VSA6(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findEState_VSA7(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the EState_VSA7 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The EState_VSA7 value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.EState_VSA7(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findEState_VSA8(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the EState_VSA8 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The EState_VSA8 value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.EState_VSA8(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findEState_VSA9(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the EState_VSA9 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The EState_VSA9 value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.EState_VSA9(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findEState_VSA10(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the EState_VSA10 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The EState_VSA10 value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.EState_VSA10(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findEState_VSA11(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the EState_VSA11 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The EState_VSA11 value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.EState_VSA11(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findMaxAbsEStateIndex(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the MaxAbsEStateIndex descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The MaxAbsEStateIndex value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.MaxAbsEStateIndex(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findMaxEStateIndex(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the MaxEStateIndex descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The MaxEStateIndex value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.MaxEStateIndex(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findMinAbsEStateIndex(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the MinAbsEStateIndex descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The MinAbsEStateIndex value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.MinAbsEStateIndex(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findMinEStateIndex(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the MinEStateIndex descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The MinEStateIndex value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.MinEStateIndex(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

#endregion

def findExactMolWt(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the exact molecular weight of the molecule.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The exact molecular weight of the molecule or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.ExactMolWt(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findFpDensityMorgan1(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the Morgan fingerprint, radius 1 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The Morgan fingerprint, radius 1 descriptor or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.FpDensityMorgan1(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findFpDensityMorgan2(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the Morgan fingerprint, radius 2 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The Morgan fingerprint, radius 2 descriptor or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.FpDensityMorgan2(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findFpDensityMorgan3(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the Morgan fingerprint, radius 3 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The Morgan fingerprint, radius 3 descriptor or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.FpDensityMorgan3(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

#region fr_ descriptors
def findfr_Al_COO(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the fr_Al_COO descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The fr_Al_COO value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.fr_Al_COO(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findfr_Al_OH(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the fr_Al_OH descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The fr_Al_OH value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.fr_Al_OH(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findfr_Al_OH_noTert(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the fr_Al_OH_noTert descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The fr_Al_OH_noTert value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.fr_Al_OH_noTert(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findfr_ArN(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the fr_ArN descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The fr_ArN value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.fr_ArN(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findfr_Ar_COO(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the fr_Ar_COO descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The fr_Ar_COO value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.fr_Ar_COO(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findfr_Ar_N(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the fr_Ar_N descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The fr_Ar_N value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.fr_Ar_N(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findfr_Ar_NH(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the fr_Ar_NH descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The fr_Ar_NH value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.fr_Ar_NH(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findfr_Ar_OH(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the fr_Ar_OH descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The fr_Ar_OH value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.fr_Ar_OH(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findfr_COO(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the fr_COO descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The fr_COO value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.fr_COO(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findfr_COO2(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the fr_COO2 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The fr_COO2 value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.fr_COO2(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findfr_C_O(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the fr_C_O descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The fr_C_O value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.fr_C_O(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findfr_C_O_noCOO(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the fr_C_O_noCOO descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The fr_C_O_noCOO value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.fr_C_O_noCOO(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findfr_C_S(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the fr_C_S descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The fr_C_S value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.fr_C_S(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findfr_HOCCN(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the fr_HOCCN descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The fr_HOCCN value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.fr_HOCCN(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findfr_Imine(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the fr_Imine descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The fr_Imine value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.fr_Imine(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findfr_NH0(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the fr_NH0 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The fr_NH0 value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.fr_NH0(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findfr_NH1(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the fr_NH1 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The fr_NH1 value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.fr_NH1(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findfr_NH2(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the fr_NH2 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The fr_NH2 value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.fr_NH2(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findfr_N_O(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the fr_N_O descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The fr_N_O value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.fr_N_O(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findfr_Ndealkylation1(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the fr_Ndealkylation1 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The fr_Ndealkylation1 value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.fr_Ndealkylation1(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findfr_Ndealkylation2(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the fr_Ndealkylation2 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The fr_Ndealkylation2 value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.fr_Ndealkylation2(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findfr_Nhpyrrole(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the fr_Nhpyrrole descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The fr_Nhpyrrole value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.fr_Nhpyrrole(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findfr_SH(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the fr_SH descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The fr_SH value or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.fr_SH(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findfr_aldehyde(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the fr_aldehyde descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The fr_aldehyde value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.fr_aldehyde(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findfr_alkyl_carbamate(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the fr_alkyl_carbamate descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The fr_alkyl_carbamate value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.fr_alkyl_carbamate(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findfr_alkyl_halide(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the fr_alkyl_halide descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The fr_alkyl_halide value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.fr_alkyl_halide(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findfr_allylic_oxid(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the fr_allylic_oxid descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The fr_allylic_oxid value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.fr_allylic_oxid(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findfr_amide(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the fr_amide descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The fr_amide value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.fr_amide(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findfr_amidine(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the fr_amidine descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The fr_amidine value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.fr_amidine(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findfr_aniline(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the fr_aniline descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The fr_aniline value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.fr_aniline(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findfr_aryl_methyl(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the fr_aryl_methyl descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The fr_aryl_methyl value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.fr_aryl_methyl(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findfr_azide(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the fr_azide descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The fr_azide value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.fr_azide(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findfr_azo(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the fr_azo descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The fr_azo value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.fr_azo(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findfr_barbitur(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the fr_barbitur descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The fr_barbitur value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.fr_barbitur(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findfr_benzene(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the fr_benzene descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The fr_benzene value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.fr_benzene(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findfr_benzodiazepine(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the fr_benzodiazepine descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The fr_benzodiazepine value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.fr_benzodiazepine(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findfr_bicyclic(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the fr_bicyclic descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The fr_bicyclic value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.fr_bicyclic(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findfr_diazo(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the fr_diazo descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The fr_diazo value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.fr_diazo(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findfr_dihydropyridine(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the fr_dihydropyridine descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The fr_dihydropyridine value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.fr_dihydropyridine(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findfr_epoxide(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the fr_epoxide descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The fr_epoxide value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.fr_epoxide(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findfr_ester(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the fr_ester descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The fr_ester value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.fr_ester(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findfr_ether(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the fr_ether descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The fr_ether value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.fr_ether(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findfr_furan(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the fr_furan descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The fr_furan value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.fr_furan(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findfr_guanido(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the fr_guanido descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The fr_guanido value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.fr_guanido(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findfr_halogen(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the fr_halogen descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The fr_halogen value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.fr_halogen(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findfr_hdrzine(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the fr_hdrzine descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The fr_hdrzine value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.fr_hdrzine(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findfr_hdrzone(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the fr_hdrzone descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The fr_hdrzone value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.fr_hdrzone(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findfr_imidazole(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the fr_imidazole descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The fr_imidazole value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.fr_imidazole(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findfr_imide(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the fr_imide descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The fr_imide value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.fr_imide(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findfr_isocyan(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the fr_isocyan descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The fr_isocyan value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.fr_isocyan(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findfr_isothiocyan(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the fr_isothiocyan descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The fr_isothiocyan value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.fr_isothiocyan(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findfr_ketone(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the fr_ketone descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The fr_ketone value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.fr_ketone(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findfr_ketone_Topliss(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the fr_ketone_Topliss descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The fr_ketone_Topliss value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.fr_ketone_Topliss(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findfr_lactam(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the fr_lactam descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The fr_lactam value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.fr_lactam(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findfr_lactone(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the fr_lactone descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The fr_lactone value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.fr_lactone(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findfr_methoxy(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the fr_methoxy descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The fr_methoxy value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.fr_methoxy(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findfr_morpholine(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the fr_morpholine descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The fr_morpholine value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.fr_morpholine(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findfr_nitrile(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the fr_nitrile descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The fr_nitrile value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.fr_nitrile(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findfr_nitro(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the fr_nitro descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The fr_nitro value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.fr_nitro(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findfr_nitro_arom(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the fr_nitro_arom descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The fr_nitro_arom value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.fr_nitro_arom(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findfr_nitro_arom_nonortho(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the fr_nitro_arom_nonortho descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The fr_nitro_arom_nonortho value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.fr_nitro_arom_nonortho(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findfr_nitroso(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the fr_nitroso descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The fr_nitroso value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.fr_nitroso(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findfr_oxazole(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the fr_oxazole descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The fr_oxazole value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.fr_oxazole(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findfr_oxime(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the fr_oxime descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The fr_oxime value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.fr_oxime(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findfr_para_hydroxylation(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the fr_para_hydroxylation descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The fr_para_hydroxylation value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.fr_para_hydroxylation(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findfr_phenol(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the fr_phenol descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The fr_phenol value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.fr_phenol(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findfr_phenol_noOrthoHbond(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the fr_phenol_noOrthoHbond descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The fr_phenol_noOrthoHbond value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.fr_phenol_noOrthoHbond(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findfr_phos_acid(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the fr_phos_acid descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The fr_phos_acid value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.fr_phos_acid(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findfr_phos_ester(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the fr_phos_ester descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The fr_phos_ester value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.fr_phos_ester(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findfr_piperdine(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the fr_piperdine descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The fr_piperdine value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.fr_piperdine(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findfr_piperzine(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the fr_piperzine descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The fr_piperzine value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.fr_piperzine(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findfr_priamide(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the fr_priamide descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The fr_priamide value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.fr_priamide(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findfr_prisulfonamd(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the fr_prisulfonamd descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The fr_prisulfonamd value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.fr_prisulfonamd(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findfr_pyridine(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the fr_pyridine descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The fr_pyridine value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.fr_pyridine(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findfr_quatN(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the fr_quatN descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The fr_quatN value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.fr_quatN(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findfr_sulfide(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the fr_sulfide descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The fr_sulfide value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.fr_sulfide(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findfr_sulfonamd(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the fr_sulfonamd descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The fr_sulfonamd value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.fr_sulfonamd(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findfr_sulfone(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the fr_sulfone descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The fr_sulfone value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.fr_sulfone(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findfr_term_acetylene(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the fr_term_acetylene descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The fr_term_acetylene value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.fr_term_acetylene(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findfr_tetrazole(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the fr_tetrazole descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The fr_tetrazole value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.fr_tetrazole(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findfr_thiazole(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the fr_thiazole descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The fr_thiazole value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.fr_thiazole(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findfr_thiocyan(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the fr_thiocyan descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The fr_thiocyan value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.fr_thiocyan(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findfr_thiophene(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the fr_thiophene descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The fr_thiophene value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.fr_thiophene(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findfr_unbrch_alkane(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the fr_unbrch_alkane descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The fr_unbrch_alkane value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.fr_unbrch_alkane(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findfr_urea(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the fr_urea descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The fr_urea value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.fr_urea(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

#endregion

def findFractionCSP3(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the FractionCSP3 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The FractionCSP3 value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.FractionCSP3(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findHallKierAlpha(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the HallKierAlpha descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The HallKierAlpha value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.HallKierAlpha(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findHeavyAtomMolWt(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the heavy atom molecular weight of the molecule.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The heavy atom molecular weight of the molecule or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.HeavyAtomMolWt(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findHeavyAtomCount(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the HeavyAtomCount descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The HeavyAtomCount value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.HeavyAtomCount(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findIpc(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the Ipc descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The Ipc value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.Ipc(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

#region Kappa descriptors
def findKappa1(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the Kappa1 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The Kappa1 value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.Kappa1(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findKappa2(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the Kappa2 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The Kappa2 value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.Kappa2(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findKappa3(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the Kappa3 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The Kappa3 value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.Kappa3(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

#endregion

def findLabuteASA(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the LabuteASA descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The LabuteASA value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.LabuteASA(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findMaxAbsPartialCharge(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the maximum absolute partial charge of the molecule.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The maximum absolute partial charge of the molecule or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.MaxAbsPartialCharge(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findMaxPartialCharge(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the absolute partial charge of the molecule.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The absolute partial charge of the molecule or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.MaxPartialCharge(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findMinAbsPartialCharge(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the minimum absolute partial charge of the molecule.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The minimum absolute partial charge of the molecule or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.MinAbsPartialCharge(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findMinPartialCharge(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the minimum partial charge of the molecule.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The minimum partial charge of the molecule or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.MinPartialCharge(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findMolLogP(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the MolLogP descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The MolLogP value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.MolLogP(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findMolMR(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the MolMR descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The MolMR value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.MolMR(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findMolWt(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the molecular weight of the molecule.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The molecular weight of the molecule or None if parsing the descriptor fails.
    '''

    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.MolWt(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

#region 'count' descriptors
def findNHOHCount(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the NHOHCount descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The NHOHCount value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.NHOHCount(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findNOCount(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the NOCount descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The NOCount value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.NOCount(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findNumAliphaticCarbocycles(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the NumAliphaticCarbocycles descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The NumAliphaticCarbocycles value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.NumAliphaticCarbocycles(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findNumAliphaticHeterocycles(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the NumAliphaticHeterocycles descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The NumAliphaticHeterocycles value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.NumAliphaticHeterocycles(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findNumAliphaticRings(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the NumAliphaticRings descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The NumAliphaticRings value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.NumAliphaticRings(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findNumAromaticCarbocycles(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the NumAromaticCarbocycles descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The NumAromaticCarbocycles value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.NumAromaticCarbocycles(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findNumAromaticHeterocycles(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the NumAromaticHeterocycles descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The NumAromaticHeterocycles value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.NumAromaticHeterocycles(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findNumAromaticRings(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the NumAromaticRings descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The NumAromaticRings value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.NumAromaticRings(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findNumHAcceptors(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the NumHAcceptors descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The NumHAcceptors value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.NumHAcceptors(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findNumHDonors(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the NumHDonors descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The NumHDonors value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.NumHDonors(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findNumHeteroatoms(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the NumHeteroatoms descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The NumHeteroatoms value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.NumHeteroatoms(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findNumRadicalElectrons(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the number of radical electrons in the molecule.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The number of radical electrons in the molecule or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.NumRadicalElectrons(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findNumRotatableBonds(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the NumRotatableBonds descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The NumRotatableBonds value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.NumRotatableBonds(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findNumSaturatedCarbocycles(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the NumSaturatedCarbocycles descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The NumSaturatedCarbocycles value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.NumSaturatedCarbocycles(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findNumSaturatedHeterocycles(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the NumSaturatedHeterocycles descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The NumSaturatedHeterocycles value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.NumSaturatedHeterocycles(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findNumSaturatedRings(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the NumSaturatedRings descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The NumSaturatedRings value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.NumSaturatedRings(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findNumValenceElectrons(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the number of valence electrons in the molecule.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The number of valence electrons in the moleculeor None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.NumValenceElectrons(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findRingCount(molecule: rdkit.Chem.rdchem.Mol) -> Union[int, None]: # type: ignore
    '''Compute the RingCount descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    int | None
        The RingCount value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.RingCount(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None
#endregion

#region PEOE_VSA descriptors
def findPEOE_VSA1(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the PEOE_VSA1 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The PEOE_VSA1 value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.PEOE_VSA1(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findPEOE_VSA2(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the PEOE_VSA2 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The PEOE_VSA2 value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.PEOE_VSA2(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findPEOE_VSA3(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the PEOE_VSA3 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The PEOE_VSA3 value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.PEOE_VSA3(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findPEOE_VSA4(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the PEOE_VSA4 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The PEOE_VSA4 value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.PEOE_VSA4(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findPEOE_VSA5(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the PEOE_VSA5 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The PEOE_VSA5 value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.PEOE_VSA5(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findPEOE_VSA6(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the PEOE_VSA6 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The PEOE_VSA6 value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.PEOE_VSA6(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findPEOE_VSA7(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the PEOE_VSA7 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The PEOE_VSA7 value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.PEOE_VSA7(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findPEOE_VSA8(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the PEOE_VSA8 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The PEOE_VSA8 value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.PEOE_VSA8(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findPEOE_VSA9(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the PEOE_VSA9 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The PEOE_VSA9 value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.PEOE_VSA9(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findPEOE_VSA10(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the PEOE_VSA10 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The PEOE_VSA10 value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.PEOE_VSA10(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findPEOE_VSA11(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the PEOE_VSA11 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The PEOE_VSA11 value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.PEOE_VSA11(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findPEOE_VSA12(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the PEOE_VSA12 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The PEOE_VSA12 value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.PEOE_VSA12(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findPEOE_VSA13(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the PEOE_VSA13 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The PEOE_VSA13 value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.PEOE_VSA13(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findPEOE_VSA14(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the PEOE_VSA14 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The PEOE_VSA14 value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.PEOE_VSA14(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None
#endregion

def findqed(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the qed descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The qed value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.qed(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

#region SMR_VSA descriptors
def findSMR_VSA1(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the SMR_VSA1 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The SMR_VSA1 value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.SMR_VSA1(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findSMR_VSA2(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the SMR_VSA2 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The SMR_VSA2 value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.SMR_VSA2(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findSMR_VSA3(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the SMR_VSA3 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The SMR_VSA3 value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.SMR_VSA3(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findSMR_VSA4(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the SMR_VSA4 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The SMR_VSA4 value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.SMR_VSA4(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findSMR_VSA5(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the SMR_VSA5 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The SMR_VSA5 value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.SMR_VSA5(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findSMR_VSA6(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the SMR_VSA6 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The SMR_VSA6 value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.SMR_VSA6(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findSMR_VSA7(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the SMR_VSA7 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The SMR_VSA7 value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.SMR_VSA7(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findSMR_VSA8(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the SMR_VSA8 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The SMR_VSA8 value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.SMR_VSA8(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findSMR_VSA9(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the SMR_VSA9 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The SMR_VSA9 value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.SMR_VSA9(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findSMR_VSA10(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the SMR_VSA10 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The SMR_VSA10 value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.SMR_VSA10(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None
#endregion

#region SlogP_VSA descriptors
def findSlogP_VSA1(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the SlogP_VSA1 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The SlogP_VSA1 value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.SlogP_VSA1(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findSlogP_VSA2(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the SlogP_VSA2 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The SlogP_VSA2 value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.SlogP_VSA2(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findSlogP_VSA3(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the SlogP_VSA3 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The SlogP_VSA3 value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.SlogP_VSA3(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findSlogP_VSA4(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the SlogP_VSA4 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The SlogP_VSA4 value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.SlogP_VSA4(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findSlogP_VSA5(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the SlogP_VSA5 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The SlogP_VSA5 value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.SlogP_VSA5(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findSlogP_VSA6(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the SlogP_VSA6 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The SlogP_VSA6 value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.SlogP_VSA6(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findSlogP_VSA7(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the SlogP_VSA7 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The SlogP_VSA7 value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.SlogP_VSA7(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findSlogP_VSA8(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the SlogP_VSA8 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The SlogP_VSA8 value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.SlogP_VSA8(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findSlogP_VSA9(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the SlogP_VSA9 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The SlogP_VSA9 value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.SlogP_VSA9(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findSlogP_VSA10(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the SlogP_VSA10 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The SlogP_VSA10 value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.SlogP_VSA10(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findSlogP_VSA11(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the SlogP_VSA11 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The SlogP_VSA11 value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.SlogP_VSA11(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findSlogP_VSA12(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the SlogP_VSA12 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The SlogP_VSA12 value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.SlogP_VSA12(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None
#endregion

def findTPSA(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the TPSA descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The TPSA value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.TPSA(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

#region VSA_EState descriptors
def findVSA_EState1(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the VSA_EState1 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The VSA_EState1 value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.VSA_EState1(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findVSA_EState2(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the VSA_EState2 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The VSA_EState2 value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.VSA_EState2(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findVSA_EState3(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the VSA_EState3 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The VSA_EState3 value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.VSA_EState3(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findVSA_EState4(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the VSA_EState4 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The VSA_EState4 value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.VSA_EState4(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findVSA_EState5(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the VSA_EState5 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The VSA_EState5 value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.VSA_EState5(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findVSA_EState6(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the VSA_EState6 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The VSA_EState6 value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.VSA_EState6(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findVSA_EState7(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the VSA_EState7 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The VSA_EState7 value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.VSA_EState7(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findVSA_EState8(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the VSA_EState8 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The VSA_EState8 value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.VSA_EState8(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findVSA_EState9(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the VSA_EState9 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The VSA_EState9 value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.VSA_EState9(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findVSA_EState10(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the VSA_EState10 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The VSA_EState10 value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors.VSA_EState10(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None
#endregion

#region 3D descriptors
def findAUTOCORR3D(molecule: rdkit.Chem.rdchem.Mol) -> Union[List[float], None]: # type: ignore
    '''Compute the AUTOCORR3D descriptors.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    List[float] | None
        The AUTOCORR3D values or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors3D.rdMolDescriptors.CalcAUTOCORR3D(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
        return None

    _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findAsphericity(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the Asphericity descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The Asphericity value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors3D.Asphericity(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findEccentricity(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the Eccentricity descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The Eccentricity value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors3D.Eccentricity(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findInertialShapeFactor(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the InertialShapeFactor descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The InertialShapeFactor value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors3D.InertialShapeFactor(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findNPR1(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the NPR1 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The NPR1 value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors3D.NPR1(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findNPR2(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the NPR2 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The NPR2 value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors3D.NPR2(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findPMI1(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the PMI1 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The PMI1 value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors3D.PMI1(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findPMI2(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the PMI2 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The PMI2 value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors3D.PMI2(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findPMI3(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the PMI3 descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The PMI3 value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors3D.PMI3(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findRadiusOfGyration(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the RadiusOfGyration descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The RadiusOfGyration value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors3D.RadiusOfGyration(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None

def findSpherocityIndex(molecule: rdkit.Chem.rdchem.Mol) -> Union[float, None]: # type: ignore
    '''Compute the SpherocityIndex descriptor.

    Parameters
    ----------
    molecule : rdkit.Chem.rdchem.Mol
        The molecule to be evaluated.

    Returns
    -------
    float | None
        The SpherocityIndex value or None if parsing the descriptor fails.
    '''
    
    if molecule:
        if type(molecule) == Chem.rdchem.Mol:
            return Descriptors3D.SpherocityIndex(molecule) # type: ignore
        _ = ocerror.Error.wrong_type(f"The molecule '{molecule}' has wrong type! Expected 'rdkit.Chem.rdchem.Mol' and got '{type(molecule)}'")
    else:
        _ = ocerror.Error.not_set(f"The variable is not set.")

    return None
#endregion
