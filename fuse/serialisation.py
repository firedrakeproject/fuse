import json
from fuse import *
from fuse.groups import GroupMemberRep
from fuse.cells import HypercubePoint
from fuse.spaces.polynomial_spaces import ConstructedPolynomialSpace
from fuse.spaces.interpolation_spaces import InterpolationSpace
from fuse.traces import Trace
from fuse.triples import ImmersedDOFs
from fuse.tensor_products import TensorProductTriple
from fuse.enriched import EnrichedElement
import sympy as sp


class ElementSerialiser():
    """
    This class provides encoding and decoding to json for objects in the
    fuse language.

    Methods
    --------

    encode: obj: fuse class
        - converts object to a json representation
    decode: obj_str: String
        - converts json string to obj
    """

    def __init__(self):
        self.obj_id_counter = {}
        self.seen_objs = {}
        self.decoded = {}
        self.obj_storage = {}

        self.obj_types = {"Cell": Point,
                          "HypercubeCell": HypercubePoint,
                          "Edge": Edge,
                          "Triple": ElementTriple,
                          "VectorTriple": VectorTriple,
                          "MixedTriple": MixedTriple,
                          "TensorProductTriple": TensorProductTriple,
                          "EnrichedElement": EnrichedElement,
                          "Group": GroupRepresentation,
                          "GroupMember": GroupMemberRep,
                          "PermutationSet": PermutationSetRepresentation,
                          "InterpolationSpace": InterpolationSpace,
                          "PolynomialSpace": PolynomialSpace,
                          "ConstructedPolynomialSpace": ConstructedPolynomialSpace,
                          "DOF": DOF,
                          "ImmersedDOF": ImmersedDOFs,
                          "DOFGen": DOFGenerator,
                          "Delta": DeltaPairing,
                          "L2Inner": L2Pairing,
                          "BarycentricPolynomialKernel": BarycentricPolynomialKernel,
                          "VectorKernel": VectorKernel,
                          "PolynomialKernel": PolynomialKernel,
                          "PointKernel": PointKernel,
                          "ComponentKernel": ComponentKernel,
                          "Trace": Trace,
                          "FormAction": FormAction,
                          "SymmetricTensorAction": SymmetricTensorAction,
                          }

    def encode(self, obj):
        base_obj = self.encode_traverse(obj)
        self.obj_storage["encoded_obj"] = base_obj
        return json.dumps(self.obj_storage, indent=2)

    def decode(self, obj_str):
        obj_dict = json.loads(obj_str)
        obj = self.decode_traverse(obj_dict["encoded_obj"], obj_dict)
        return obj

    def encode_traverse(self, obj, path=[]):
        obj_dict = {}

        if isinstance(obj, list) or isinstance(obj, tuple):
            res_array = [{} for i in range(len(obj))]
            for i in range(len(obj)):
                dfs_res = self.encode_traverse(obj[i], path + [i])
                res_array[i] = dfs_res
            return res_array

        # Some sympy objects are not hashable, so we must accept we may serialise them twice.
        if isinstance(obj, sp.core.containers.Tuple) or isinstance(obj, sp.Expr) or isinstance(obj, sp.Matrix) or isinstance(obj, sp.Poly):
            return "Sympy/" + sp.srepr(obj)

        if id(obj) in self.seen_objs:
            return self.seen_objs[id(obj)]["id"]

        if hasattr(obj, "_to_dict"):
            for (key, val) in obj._to_dict().items():
                obj_dict[key] = self.encode_traverse(val, path + [key])
            obj_id = self.get_id(obj)
            self.store_obj(obj, obj.dict_id(), obj_id, obj_dict, path)
            return obj.dict_id() + "/" + str(obj_id)

        return obj

    def get_id(self, obj):
        obj_name = obj.dict_id()
        if obj_name in self.obj_id_counter.keys():
            obj_id = self.obj_id_counter[obj_name]
            self.obj_id_counter[obj_name] += 1
        else:
            obj_id = 0
            self.obj_id_counter[obj_name] = 1
        return obj_id

    def store_obj(self, obj, name, obj_id, obj_dict, path):
        # keyed by identity: objects that are merely equal are stored separately
        self.seen_objs[id(obj)] = {"obj": obj, "id": name + "/" + str(obj_id), "path": path, "dict": obj_dict}
        if name in self.obj_storage.keys():
            self.obj_storage[name][obj_id] = obj_dict
        else:
            self.obj_storage[name] = {obj_id: obj_dict}

    def decode_traverse(self, obj, obj_dict):

        if isinstance(obj, str):
            split_str = obj.split("/")
            if split_str[0] in self.obj_types.keys():
                if obj not in self.decoded:
                    name, obj_id = split_str[0], split_str[1]
                    sub_dict = {key: self.decode_traverse(value, obj_dict)
                                for key, value in obj_dict[name][obj_id].items()}
                    self.decoded[obj] = self.obj_types[name]._from_dict(sub_dict)
                return self.decoded[obj]
            elif split_str[0] == "Sympy":
                return sp.parse_expr(" ".join(split_str[1:]))
            else:
                return obj
        elif isinstance(obj, list) or isinstance(obj, tuple):
            res_array = [0 for i in range(len(obj))]
            for i in range(len(obj)):
                dfs_res = self.decode_traverse(obj[i], obj_dict)
                res_array[i] = dfs_res
            return res_array

        return obj
